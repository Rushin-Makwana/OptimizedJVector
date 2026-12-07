/*
 * Copyright DataStax, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.github.jbellis.jvector.example.tutorial;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.PriorityQueue;
import java.util.Random;
import java.util.Set;

import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.SearchResult;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;

/**
 * VectorIntroProfile: Scaled Workload Benchmark and End-to-End Quality Verifier.
 *
 * <p>Features:
 * <ul>
 *   <li>Builds an HNSW/Vamana graph index over 20,000 clustered 128-dimensional float vectors.</li>
 *   <li>Executes 5,000 multi-query vector searches retrieving top-K (K=50) nearest neighbors.</li>
 *   <li>Logs node-by-node search results to a timestamped CSV (search_results_nodes_*.csv).</li>
 *   <li>Computes exact brute-force linear scan ground truth (O(N*D)) to verify Recall@50.</li>
 *   <li>Calculates average Top-1 and Top-50 neighborhood similarity scores for quality assurance.</li>
 * </ul>
 */
public class VectorIntroProfile {

    /**
     * Helper class for ranking nearest neighbors during ground-truth evaluation.
     * Declared as a static class to ensure full compatibility with Java 11+.
     */
    private static class ScoredNode implements Comparable<ScoredNode> {
        final int node;
        final float score;

        ScoredNode(int node, float score) {
            this.node = node;
            this.score = score;
        }

        @Override
        public int compareTo(ScoredNode o) {
            return Float.compare(this.score, o.score);
        }
    }

    public static void main(String[] args) throws IOException {
        VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();

        // 1. Scaled parameters for energy profiling
        int dimension = 128;
        int numBaseVectors = 20_000;
        int numClusters = 50;
        float clusterStdDev = 0.08f;
        int numQueries = 5000;
        int topK = 50;
        Random random = new Random(42L);

        System.out.println("Generating " + numBaseVectors + " clustered vectors (dim=" + dimension + ")...");
        List<VectorFloat<?>> baseVectors = generateClusteredVectors(
                vts, numBaseVectors, dimension, numClusters, clusterStdDev, random);
        RandomAccessVectorValues ravv = new ListRandomAccessVectorValues(baseVectors, dimension);

        // 2. Graph builder setup
        VectorSimilarityFunction similarityFunction = VectorSimilarityFunction.EUCLIDEAN;
        BuildScoreProvider bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, similarityFunction);

        int M = 32;
        int efConstruction = 100;
        float neighborOverflow = 1.2f;
        float alpha = 1.2f;
        boolean addHierarchy = true;
        boolean refineFinalGraph = true;

        System.out.println("Building graph index...");
        long startBuild = System.currentTimeMillis();
        ImmutableGraphIndex graph;
        try (GraphIndexBuilder builder = new GraphIndexBuilder(
                bsp, dimension, M, efConstruction, neighborOverflow, alpha, addHierarchy, refineFinalGraph)) {
            graph = builder.build(ravv);
        }
        System.out.println("Graph built in " + (System.currentTimeMillis() - startBuild) + " ms.");

        // 3. Generate query vectors (sampled from same cluster space)
        List<VectorFloat<?>> queryVectors = generateClusteredVectors(
                vts, numQueries, dimension, numClusters, clusterStdDev, random);

        // 4. Multi-query search loop with Node-by-Node Logging and Quality Verification
        String timestamp = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss"));
        String outputFilename = "search_results_nodes_" + timestamp + ".csv";

        System.out.println("Executing " + numQueries + " queries and recording nodes to " + outputFilename + "...");
        long startSearch = System.currentTimeMillis();
        long totalResultNodes = 0;

        double totalTop1Score = 0.0;
        double totalNeighborhoodScore = 0.0;
        int groundTruthSampleSize = Math.min(100, numQueries); // Verify recall against ground truth on first 100 queries
        double totalRecall = 0.0;

        try (PrintWriter writer = new PrintWriter(new BufferedWriter(new FileWriter(outputFilename)));
             GraphSearcher searcher = new GraphSearcher(graph))
        {
            // Write CSV header
            writer.println("query_id,rank,node_id,score");

            int queryId = 0;
            for (VectorFloat<?> query : queryVectors) {
                SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(query, similarityFunction, ravv);
                SearchResult result = searcher.search(ssp, topK, Bits.ALL);
                SearchResult.NodeScore[] nodes = result.getNodes();
                totalResultNodes += nodes.length;

                if (nodes.length > 0) {
                    totalTop1Score += nodes[0].score;
                    for (SearchResult.NodeScore ns : nodes) {
                        totalNeighborhoodScore += ns.score;
                    }
                }

                // Node-by-node CSV logging
                for (int rank = 0; rank < nodes.length; rank++) {
                    writer.println(queryId + "," + rank + "," + nodes[rank].node + "," + nodes[rank].score);
                }

                // Compute exact Recall@K against brute-force scan for the sample subset
                if (queryId < groundTruthSampleSize) {
                    Set<Integer> trueTopK = computeExactGroundTruth(query, ravv, similarityFunction, topK);
                    int hits = 0;
                    for (SearchResult.NodeScore ns : nodes) {
                        if (trueTopK.contains(ns.node)) {
                            hits++;
                        }
                    }
                    totalRecall += (double) hits / topK;
                }

                queryId++;
            }
        }

        long searchDuration = System.currentTimeMillis() - startSearch;
        double avgTop1Score = totalTop1Score / numQueries;
        double avgNodeScore = totalNeighborhoodScore / totalResultNodes;
        double avgRecallAtK = (totalRecall / groundTruthSampleSize) * 100.0;

        // Print Search Quality & Consistency Summary
        System.out.println("Search completed in " + searchDuration + " ms. Total nodes retrieved: " + totalResultNodes);
        System.out.println("Results successfully recorded to: " + outputFilename);
        System.out.println("==================================================");
        System.out.println("            SEARCH QUALITY VERIFICATION           ");
        System.out.println("==================================================");
        System.out.printf("Total Queries Executed:        %d%n", numQueries);
        System.out.printf("Average Latency per Query:     %.3f ms%n", (double) searchDuration / numQueries);
        System.out.printf("Avg Top-1 Nearest Score:       %.6f%n", avgTop1Score);
        System.out.printf("Avg Top-%d Neighborhood Score:  %.6f%n", topK, avgNodeScore);
        System.out.printf("Empirical Recall@%d:            %.2f%%%n", topK, avgRecallAtK);
        System.out.println("==================================================");

        if (avgRecallAtK >= 90.0) {
            System.out.println("STATUS: PASS (High-quality approximate solutions verified).");
        } else {
            System.err.println("STATUS: WARNING (Recall is below 90% threshold).");
        }
    }

    /**
     * Computes exact ground truth nearest neighbors using brute-force linear scan.
     */
    private static Set<Integer> computeExactGroundTruth(
            VectorFloat<?> query,
            RandomAccessVectorValues ravv,
            VectorSimilarityFunction vsf,
            int topK) {

        PriorityQueue<ScoredNode> minHeap = new PriorityQueue<>(topK);
        int size = ravv.size();

        for (int i = 0; i < size; i++) {
            float score = vsf.compare(query, ravv.getVector(i));
            if (minHeap.size() < topK) {
                minHeap.offer(new ScoredNode(i, score));
            } else if (score > minHeap.peek().score) {
                minHeap.poll();
                minHeap.offer(new ScoredNode(i, score));
            }
        }

        Set<Integer> trueNeighbors = new HashSet<>(topK);
        for (ScoredNode sn : minHeap) {
            trueNeighbors.add(sn.node);
        }
        return trueNeighbors;
    }

    /**
     * Generates unnormalized clustered synthetic vectors in R^D.
     */
    private static List<VectorFloat<?>> generateClusteredVectors(
            VectorTypeSupport vts,
            int count,
            int dimension,
            int numClusters,
            float stdDev,
            Random random) {

        float[][] centroids = new float[numClusters][dimension];
        for (int c = 0; c < numClusters; c++) {
            for (int d = 0; d < dimension; d++) {
                centroids[c][d] = random.nextFloat() * 2.0f - 1.0f;
            }
        }

        List<VectorFloat<?>> vectors = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            int centroidIdx = random.nextInt(numClusters);
            float[] vec = new float[dimension];
            for (int d = 0; d < dimension; d++) {
                vec[d] = centroids[centroidIdx][d] + (float) (random.nextGaussian() * stdDev);
            }
            vectors.add(vts.createFloatVector(vec));
        }

        return vectors;
    }
}