package neb.ai.similarity;

import java.util.Objects;

public final class SimilarityCalculator {

    private SimilarityCalculator() {
    }

    public static float dotProduct(float[] a, float[] b) {
        validateSameLength(a, b);
        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            sum += (double) a[i] * b[i];
        }
        return (float) sum;
    }

    public static float cosineSimilarity(float[] a, float[] b) {
        validateSameLength(a, b);
        double dot = 0.0;
        double normA = 0.0;
        double normB = 0.0;

        for (int i = 0; i < a.length; i++) {
            double va = a[i];
            double vb = b[i];
            dot += va * vb;
            normA += va * va;
            normB += vb * vb;
        }

        double denominator = Math.sqrt(normA) * Math.sqrt(normB);
        if (denominator < 1e-12) {
            return 0.0f;
        }
        return (float) (dot / denominator);
    }

    public static float squaredEuclideanDistance(float[] a, float[] b) {
        validateSameLength(a, b);
        double sumSq = 0.0;
        for (int i = 0; i < a.length; i++) {
            double diff = (double) a[i] - b[i];
            sumSq += diff * diff;
        }
        return (float) sumSq;
    }

    public static float euclideanDistance(float[] a, float[] b) {
        return (float) Math.sqrt(squaredEuclideanDistance(a, b));
    }

    public static float manhattanDistance(float[] a, float[] b) {
        validateSameLength(a, b);
        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            sum += Math.abs((double) a[i] - b[i]);
        }
        return (float) sum;
    }

    private static void validateSameLength(float[] a, float[] b) {
        Objects.requireNonNull(a, "Vector a cannot be null");
        Objects.requireNonNull(b, "Vector b cannot be null");
        if (a.length != b.length) {
            throw new IllegalArgumentException(
                    "Vector dimensions must match: " + a.length + " vs " + b.length
            );
        }
    }
}