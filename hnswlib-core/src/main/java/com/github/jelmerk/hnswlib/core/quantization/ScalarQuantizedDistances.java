package com.github.jelmerk.hnswlib.core.quantization;

import com.github.jelmerk.hnswlib.core.DistanceFunction;

/**
 * Distances between codes of {@link ScalarQuantizer}. Both codes must come from the same quantizer.
 */
public final class ScalarQuantizedDistances {

    private ScalarQuantizedDistances() {
    }

    /**
     * Approximates the euclidean distance between the vectors two codes were made from.
     */
    public static final DistanceFunction<ScalarQuantizedVector, Float> EUCLIDEAN_DISTANCE = new EuclideanDistance();

    /**
     * Approximates one minus the inner product of the vectors two codes were made from.
     */
    public static final DistanceFunction<ScalarQuantizedVector, Float> INNER_PRODUCT = new InnerProduct();

    /**
     * Approximates the euclidean distance between the vectors two codes were made from.
     *
     * @param u left code
     * @param v right code
     * @param scale scale of the codes
     * @return the distance
     */
    public static float euclideanDistance(byte[] u, byte[] v, float scale) {
        return euclideanDistance(squaredDifference(u, v), scale);
    }

    /**
     * Approximates one minus the inner product of the vectors two codes were made from.
     *
     * @param u left code
     * @param uCorrection correction of the left code
     * @param v right code
     * @param vCorrection correction of the right code
     * @param scale scale of the codes
     * @return one minus the inner product
     */
    public static float innerProduct(byte[] u, float uCorrection, byte[] v, float vCorrection, float scale) {
        return innerProduct(dotProduct(u, v), uCorrection, vCorrection, scale);
    }

    /**
     * Returns the sum of the squared differences between the unsigned bytes of {@code a} and {@code b}.
     *
     * @param a left bytes
     * @param b right bytes
     * @return the sum of squared differences
     */
    public static int squaredDifference(byte[] a, byte[] b) {
        int sum = 0;
        for (int i = 0; i < a.length; i++) {
            int diff = (a[i] & 0xff) - (b[i] & 0xff);
            sum += diff * diff;
        }
        return sum;
    }

    /**
     * Returns the dot product of the unsigned bytes of {@code a} and {@code b}.
     *
     * @param a left bytes
     * @param b right bytes
     * @return the dot product
     */
    public static int dotProduct(byte[] a, byte[] b) {
        int dot = 0;
        for (int i = 0; i < a.length; i++) {
            dot += (a[i] & 0xff) * (b[i] & 0xff);
        }
        return dot;
    }

    /**
     * Converts a sum of squared differences between two codes into their euclidean distance.
     *
     * @param squaredDifference sum of squared differences between the codes
     * @param scale scale of the codes
     * @return the distance
     */
    public static float euclideanDistance(int squaredDifference, float scale) {
        return scale * (float) Math.sqrt(squaredDifference);
    }

    /**
     * Converts the dot product of two codes into one minus the inner product of their vectors.
     *
     * @param dotProduct dot product of the codes
     * @param uCorrection correction of the left code
     * @param vCorrection correction of the right code
     * @param scale scale of the codes
     * @return one minus the inner product
     */
    public static float innerProduct(int dotProduct, float uCorrection, float vCorrection, float scale) {
        return 1 - (scale * scale * dotProduct + uCorrection + vCorrection);
    }

    static class EuclideanDistance implements DistanceFunction<ScalarQuantizedVector, Float> {

        private static final long serialVersionUID = 1L;

        @Override
        public Float distance(ScalarQuantizedVector u, ScalarQuantizedVector v) {
            return euclideanDistance(u.code(), v.code(), u.scale());
        }
    }

    static class InnerProduct implements DistanceFunction<ScalarQuantizedVector, Float> {

        private static final long serialVersionUID = 1L;

        @Override
        public Float distance(ScalarQuantizedVector u, ScalarQuantizedVector v) {
            return innerProduct(u.code(), u.correction(), v.code(), v.correction(), u.scale());
        }
    }
}
