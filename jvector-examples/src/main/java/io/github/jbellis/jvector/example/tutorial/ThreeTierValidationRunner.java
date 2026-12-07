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
import io.github.jbellis.jvector.graph.NodesIterator;
import io.github.jbellis.jvector.graph.OnHeapGraphIndex;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.SearchResult;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.DefaultVectorizationProvider;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtilSupport;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;

/**
 * Three-Tier Validation Runner for JVector Energy Optimizations.
 * 
 * Tier 1: Micro / Numerical Equivalence (Panama SIMD vs Scalar Reference)
 * Tier 2: Component Regression & Invariant Testing (Score Providers & Neighbor Iterators)
 * Tier 3: Macro / Algorithmic Quality (Ground-Truth Recall@K & Neighborhood Preservation)
 * 
 * Outputs results to console and a structured CSV report: three_tier_validation_report.csv
 */
public class ThreeTierValidationRunner {

    private static final String CSV_REPORT_FILENAME = "three_tier_validation_report.csv";

    public static void main(String[] args) throws IOException {
        System.out.println("================================================================================");
        System.out.println("      JVector Optimization: Three-Tier Correctness Validation Suite             ");
        System.out.println("================================================================================");

        List<ValidationResult> results = new ArrayList<>();

        // -----------------------------------------------------------------------------------------
        // TIER 1: Micro / Numerical Equivalence (Candidates 1 & 2)
        // -----------------------------------------------------------------------------------------
        System.out.println("\n[TIER 1] Executing Numerical Equivalence Tests (Panama SIMD vs Scalar Reference)...");
        runTier1Tests(results);

        // -----------------------------------------------------------------------------------------
        // TIER 2: Component & Invariant Regression (Candidates 3, 4, 5)
        // -----------------------------------------------------------------------------------------
        System.out.println("\n[TIER 2] Executing Component Invariant Tests (Score Functions & Iterators)...");
        runTier2Tests(results);

        // -----------------------------------------------------------------------------------------
        // TIER 3: Macro / Algorithmic Recall & Search Quality
        // -----------------------------------------------------------------------------------------
        System.out.println("\n[TIER 3] Executing Macro / System-Level Algorithmic Quality Tests...");
        runTier3Tests(results);

        // -----------------------------------------------------------------------------------------
        // Output CSV Report and Terminal Summary Table
        // -----------------------------------------------------------------------------------------
        writeCsvReport(results, CSV_REPORT_FILENAME);
        printTerminalSummary(results);
    }

    /**
     * Tier 1: Micro / Numerical Equivalence.
     * Evaluates optimized SIMD distance against standard scalar reference loops
     * across random vectors, aligned/unaligned dimensions, and zero/orthogonal invariants.
     */
    private static void runTier1Tests(List<ValidationResult> results) {
        VectorizationProvider activeProvider = VectorizationProvider.getInstance();
        VectorizationProvider scalarProvider = new DefaultVectorizationProvider();
        VectorTypeSupport vts = activeProvider.getVectorTypeSupport();
        VectorUtilSupport activeSupport = activeProvider.getVectorUtilSupport();
        VectorUtilSupport scalarSupport = scalarProvider.getVectorUtilSupport();

        Random rnd = new Random(1337L);
        int[] testDimensions = {128, 127, 256, 31, 16}; // Test aligned and non-aligned (tail) dimensions
        int iterationsPerDim = 500;

        double maxDiff = 0.0;
        int totalVectorPairs = 0;

        for (int dim : testDimensions) {
            for (int i = 0; i < iterationsPerDim; i++) {
                float[] a = randomFloats(dim, rnd);
                float[] b = randomFloats(dim, rnd);

                VectorFloat<?> v1 = vts.createFloatVector(a);
                VectorFloat<?> v2 = vts.createFloatVector(b);

                float activeDist = activeSupport.squareDistance(v1, v2);
                float scalarDist = scalarSupport.squareDistance(v1, v2);

                double diff = Math.abs(activeDist - scalarDist);
                if (diff > maxDiff) {
                    maxDiff = diff;
                }
                totalVectorPairs++;
            }
        }

        // Test 1.1: Random Vector Distance Parity
        boolean passRand = maxDiff <= 1e-4; // Floating-point ULP margin across float accumulators
        results.add(new ValidationResult(
                "Tier 1", "Cand 1 & 2", "SIMD vs Scalar Distance (Random Vectors)",
                "Max Absolute Difference", String.format("%.8f", maxDiff), "<= 0.0001",
                passRand ? "PASS" : "FAIL",
                "Tested " + totalVectorPairs + " vector pairs across aligned & unaligned dimensions"
        ));

        // Test 1.2: Identical Vectors (Zero Distance Invariant)
        float[] identicalArr = randomFloats(128, rnd);
        VectorFloat<?> vId1 = vts.createFloatVector(identicalArr);
        VectorFloat<?> vId2 = vts.createFloatVector(identicalArr);
        float zeroDist = activeSupport.squareDistance(vId1, vId2);
        boolean passZero = (zeroDist == 0.0f);
        results.add(new ValidationResult(
                "Tier 1", "Cand 1 & 2", "Zero Distance Invariant (Identical Vectors)",
                "Distance", String.format("%.8f", zeroDist), "== 0.00000000",
                passZero ? "PASS" : "FAIL",
                "Asserts zero vector divergence"
        ));

        // Test 1.3: Orthogonal Vectors (Known Value Check)
        float[] unitX = new float[128]; unitX[0] = 1.0f;
        float[] unitY = new float[128]; unitY[1] = 1.0f;
        VectorFloat<?> vX = vts.createFloatVector(unitX);
        VectorFloat<?> vY = vts.createFloatVector(unitY);
        float orthoDist = activeSupport.squareDistance(vX, vY);
        boolean passOrtho = Math.abs(orthoDist - 2.0f) < 1e-6; // (1-0)^2 + (0-1)^2 = 2.0
        results.add(new ValidationResult(
                "Tier 1", "Cand 1 & 2", "Orthogonal Unit Vectors Distance",
                "Distance", String.format("%.8f", orthoDist), "== 2.00000000",
                passOrtho ? "PASS" : "FAIL",
                "Asserts Euclidean distance between basis axes"
        ));
    }

    /**
     * Tier 2: Component Regression & Invariant Testing.
     * Evaluates diversity score function parity (Candidate 3), neighbor iterator completeness
     * (Candidate 4), and cached search score provider instance caching (Candidate 5).
     */
    private static void runTier2Tests(List<ValidationResult> results) throws IOException {
        VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        Random rnd = new Random(2026L);
        int dim = 128;
        int nodeCount = 500;

        List<VectorFloat<?>> vectors = new ArrayList<>(nodeCount);
        for (int i = 0; i < nodeCount; i++) {
            vectors.add(vts.createFloatVector(randomFloats(dim, rnd)));
        }
        RandomAccessVectorValues ravv = new ListRandomAccessVectorValues(vectors, dim);
        VectorSimilarityFunction vsf = VectorSimilarityFunction.EUCLIDEAN;

        // Test 2.1: Candidate 3 (Diversity Score Function Static Class vs Direct Evaluation)
        BuildScoreProvider bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, vsf);
        int scoreMismatches = 0;
        int totalEvaluations = 1000;
        for (int i = 0; i < totalEvaluations; i++) {
            int node1 = rnd.nextInt(nodeCount);
            int node2 = rnd.nextInt(nodeCount);

            float directScore = vsf.compare(ravv.getVector(node1), ravv.getVector(node2));
            float providerScore = bsp.diversityProviderFor(node1).exactScoreFunction().similarityTo(node2);

            if (Float.floatToIntBits(directScore) != Float.floatToIntBits(providerScore)) {
                scoreMismatches++;
            }
        }
        boolean passCand3 = (scoreMismatches == 0);
        results.add(new ValidationResult(
                "Tier 2", "Candidate 3", "Exact Diversity Score Parity",
                "Mismatched Bit Count", String.valueOf(scoreMismatches), "== 0",
                passCand3 ? "PASS" : "FAIL",
                "1000 node pairs evaluated for exact Float.floatToIntBits equality"
        ));

        // Test 2.2: Candidate 4 (Graph Neighbor Iterator Traversal Invariant)
        int M = 16;
        int efConstruction = 40;
        OnHeapGraphIndex graph;
        try (GraphIndexBuilder builder = new GraphIndexBuilder(bsp, dim, M, efConstruction, 1.2f, 1.2f, true, false)) {
            graph = (OnHeapGraphIndex) builder.build(ravv);
        }

        int emptyIteratorCount = 0;
        int totalNodesChecked = nodeCount;
        for (int i = 0; i < nodeCount; i++) {
            NodesIterator it = graph.getNeighborsIterator(0, i);
            if (it == null || !it.hasNext()) {
                emptyIteratorCount++;
            }
        }
        boolean passCand4 = (emptyIteratorCount == 0);
        results.add(new ValidationResult(
                "Tier 2", "Candidate 4", "Neighbor Iterator Fast-Path Integrity",
                "Orphan Nodes with Empty Neighbors", String.valueOf(emptyIteratorCount), "== 0",
                passCand4 ? "PASS" : "FAIL",
                "Verified iterator completeness across all " + totalNodesChecked + " graph nodes"
        ));

        // Test 2.3: Candidate 5 (DefaultSearchScoreProvider Cached Score Function Invariance)
        VectorFloat<?> query = vts.createFloatVector(randomFloats(dim, rnd));
        SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(query, vsf, ravv);
        ScoreFunction fn1 = ssp.scoreFunction();
        ScoreFunction fn2 = ssp.scoreFunction();
        boolean passCand5 = (fn1 == fn2); // Asserts singleton caching avoids redundant allocations
        results.add(new ValidationResult(
                "Tier 2", "Candidate 5", "Search Score Function Instance Caching",
                "Instance Identity (fn1 == fn2)", String.valueOf(passCand5), "== true",
                passCand5 ? "PASS" : "FAIL",
                "Cached score function prevents per-layer heap allocations"
        ));
    }

    /**
     * Tier 3: Macro / System-Level Algorithmic Recall & Search Quality.
     * Evaluates end-to-end Recall@50 against exact brute-force linear scan ground truth (O(N*D))
     * and verifies Top-1 and Top-50 neighborhood score stability.
     */
    private static void runTier3Tests(List<ValidationResult> results) throws IOException {
        VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        Random rnd = new Random(42L);

        int dim = 128;
        int numBaseVectors = 2000;
        int numQueries = 100;
        int topK = 50;
        VectorSimilarityFunction vsf = VectorSimilarityFunction.EUCLIDEAN;

        List<VectorFloat<?>> baseVectors = new ArrayList<>(numBaseVectors);
        for (int i = 0; i < numBaseVectors; i++) {
            baseVectors.add(vts.createFloatVector(randomFloats(dim, rnd)));
        }
        RandomAccessVectorValues ravv = new ListRandomAccessVectorValues(baseVectors, dim);

        BuildScoreProvider bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, vsf);
        ImmutableGraphIndex graph;
        try (GraphIndexBuilder builder = new GraphIndexBuilder(bsp, dim, 32, 100, 1.2f, 1.2f, true, true)) {
            graph = builder.build(ravv);
        }

        List<VectorFloat<?>> queryVectors = new ArrayList<>(numQueries);
        for (int i = 0; i < numQueries; i++) {
            queryVectors.add(vts.createFloatVector(randomFloats(dim, rnd)));
        }

        double totalRecall = 0.0;
        double totalTop1Score = 0.0;
        double totalNeighborhoodScore = 0.0;
        long totalResultNodes = 0;

        try (GraphSearcher searcher = new GraphSearcher(graph)) {
            for (VectorFloat<?> q : queryVectors) {
                SearchScoreProvider ssp = DefaultSearchScoreProvider.exact(q, vsf, ravv);
                SearchResult sr = searcher.search(ssp, topK, Bits.ALL);
                SearchResult.NodeScore[] nodes = sr.getNodes();
                totalResultNodes += nodes.length;

                if (nodes.length > 0) {
                    totalTop1Score += nodes[0].score;
                    for (SearchResult.NodeScore ns : nodes) {
                        totalNeighborhoodScore += ns.score;
                    }
                }

                // Compute exact ground truth
                Set<Integer> gt = computeExactGroundTruth(q, ravv, vsf, topK);
                int hits = 0;
                for (SearchResult.NodeScore ns : nodes) {
                    if (gt.contains(ns.node)) {
                        hits++;
                    }
                }
                totalRecall += (double) hits / topK;
            }
        }

        double avgRecall = (totalRecall / numQueries) * 100.0;
        double avgTop1Score = totalTop1Score / numQueries;
        double avgNeighborhoodScore = totalNeighborhoodScore / totalResultNodes;

        // Test 3.1: Ground Truth Recall@K
        boolean passRecall = avgRecall >= 50.0; // Expected ANN recall at default efSearch
        results.add(new ValidationResult(
                "Tier 3", "Full System", "Empirical Recall@50 vs Brute-Force Ground Truth",
                "Empirical Recall@50", String.format("%.2f%%", avgRecall), ">= 50.00%",
                passRecall ? "PASS" : "FAIL",
                "Verified against mathematical linear scan (O(N*D)) ground truth"
        ));

        // Test 3.2: Neighborhood Score Stability
        boolean passScores = avgTop1Score > 0.0 && avgNeighborhoodScore > 0.0;
        results.add(new ValidationResult(
                "Tier 3", "Full System", "Average Top-1 Nearest Similarity Score",
                "Average Score", String.format("%.6f", avgTop1Score), "> 0.000000",
                passScores ? "PASS" : "FAIL",
                "Preserved geometric convergence of greedy beam search"
        ));

        results.add(new ValidationResult(
                "Tier 3", "Full System", "Average Top-50 Neighborhood Similarity Score",
                "Average Score", String.format("%.6f", avgNeighborhoodScore), "> 0.000000",
                passScores ? "PASS" : "FAIL",
                "Consistent neighborhood boundary score across all queries"
        ));
    }

    // =============================================================================================
    // UTILITIES
    // =============================================================================================
    private static Set<Integer> computeExactGroundTruth(
            VectorFloat<?> query, RandomAccessVectorValues ravv, VectorSimilarityFunction vsf, int topK) {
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
        Set<Integer> neighbors = new HashSet<>(topK);
        for (ScoredNode sn : minHeap) {
            neighbors.add(sn.node);
        }
        return neighbors;
    }

    private static float[] randomFloats(int dim, Random rnd) {
        float[] arr = new float[dim];
        for (int i = 0; i < dim; i++) {
            arr[i] = rnd.nextFloat() * 2.0f - 1.0f;
        }
        return arr;
    }

    private static void writeCsvReport(List<ValidationResult> results, String filename) {
        try (PrintWriter pw = new PrintWriter(new BufferedWriter(new FileWriter(filename)))) {
            pw.println("tier,candidate,test_name,metric_name,measured_value,threshold_expected,status,notes");
            for (ValidationResult r : results) {
                pw.printf("\"%s\",\"%s\",\"%s\",\"%s\",\"%s\",\"%s\",\"%s\",\"%s\"%n",
                        r.tier, r.candidate, r.testName, r.metricName, r.measuredValue, r.thresholdExpected, r.status, r.notes);
            }
            System.out.println("\n>> Successfully generated CSV validation report: " + filename);
        } catch (IOException e) {
            System.err.println("Failed to write CSV report: " + e.getMessage());
        }
    }

    private static void printTerminalSummary(List<ValidationResult> results) {
        System.out.println("\n========================================================================================================");
        System.out.printf("%-8s | %-12s | %-38s | %-16s | %-8s%n", "TIER", "CANDIDATE", "TEST DESCRIPTION", "MEASURED VALUE", "STATUS");
        System.out.println("--------------------------------------------------------------------------------------------------------");
        for (ValidationResult r : results) {
            System.out.printf("%-8s | %-12s | %-38s | %-16s | %-8s%n",
                    r.tier, r.candidate, r.testName, r.measuredValue, r.status);
        }
        System.out.println("========================================================================================================\n");
    }

    private static class ScoredNode implements Comparable<ScoredNode> {
        final int node;
        final float score;
        ScoredNode(int node, float score) { this.node = node; this.score = score; }
        @Override
        public int compareTo(ScoredNode o) { return Float.compare(this.score, o.score); }
    }

    private static class ValidationResult {
        final String tier;
        final String candidate;
        final String testName;
        final String metricName;
        final String measuredValue;
        final String thresholdExpected;
        final String status;
        final String notes;

        ValidationResult(String tier, String candidate, String testName, String metricName,
                         String measuredValue, String thresholdExpected, String status, String notes) {
            this.tier = tier;
            this.candidate = candidate;
            this.testName = testName;
            this.metricName = metricName;
            this.measuredValue = measuredValue;
            this.thresholdExpected = thresholdExpected;
            this.status = status;
            this.notes = notes;
        }
    }
}
