package com.github.jelmerk.hnswlib.jdk17;

import java.nio.ByteOrder;

import com.github.jelmerk.hnswlib.core.DistanceFunction;
import com.github.jelmerk.hnswlib.core.quantization.ScalarQuantizedDistances;
import com.github.jelmerk.hnswlib.core.quantization.ScalarQuantizedVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * Distances between codes of {@link com.github.jelmerk.hnswlib.core.quantization.ScalarQuantizer} that use the
 * JDK 17 vector API. Each step loads the bytes as an int vector of the preferred size and takes the four unsigned
 * bytes of every lane apart with shifts and masks.
 */
public final class Jdk17ScalarQuantizedDistances {

    private static final VectorSpecies<Integer> INTS = IntVector.SPECIES_PREFERRED;

    private static final int STEP = INTS.vectorByteSize();

    private Jdk17ScalarQuantizedDistances() {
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
        return ScalarQuantizedDistances.euclideanDistance(squaredDifference(u, v), scale);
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
        return ScalarQuantizedDistances.innerProduct(dotProduct(u, v), uCorrection, vCorrection, scale);
    }

    /**
     * Returns the sum of the squared differences between the unsigned bytes of {@code a} and {@code b}.
     *
     * @param a left bytes
     * @param b right bytes
     * @return the sum of squared differences
     */
    public static int squaredDifference(byte[] a, byte[] b) {
        IntVector sum0 = IntVector.zero(INTS);
        IntVector sum1 = IntVector.zero(INTS);
        IntVector sum2 = IntVector.zero(INTS);
        IntVector sum3 = IntVector.zero(INTS);
        int bound = a.length - a.length % STEP;
        int i = 0;
        for (; i < bound; i += STEP) {
            IntVector va = IntVector.fromByteArray(INTS, a, i, ByteOrder.LITTLE_ENDIAN);
            IntVector vb = IntVector.fromByteArray(INTS, b, i, ByteOrder.LITTLE_ENDIAN);
            IntVector diff0 = unsignedByte(va, 0).sub(unsignedByte(vb, 0));
            IntVector diff1 = unsignedByte(va, 8).sub(unsignedByte(vb, 8));
            IntVector diff2 = unsignedByte(va, 16).sub(unsignedByte(vb, 16));
            IntVector diff3 = va.lanewise(VectorOperators.LSHR, 24).sub(vb.lanewise(VectorOperators.LSHR, 24));
            sum0 = sum0.add(diff0.mul(diff0));
            sum1 = sum1.add(diff1.mul(diff1));
            sum2 = sum2.add(diff2.mul(diff2));
            sum3 = sum3.add(diff3.mul(diff3));
        }
        int result = sum0.add(sum1).add(sum2.add(sum3)).reduceLanes(VectorOperators.ADD);
        for (; i < a.length; i++) {
            int diff = (a[i] & 0xff) - (b[i] & 0xff);
            result += diff * diff;
        }
        return result;
    }

    /**
     * Returns the dot product of the unsigned bytes of {@code a} and {@code b}.
     *
     * @param a left bytes
     * @param b right bytes
     * @return the dot product
     */
    public static int dotProduct(byte[] a, byte[] b) {
        IntVector sum0 = IntVector.zero(INTS);
        IntVector sum1 = IntVector.zero(INTS);
        IntVector sum2 = IntVector.zero(INTS);
        IntVector sum3 = IntVector.zero(INTS);
        int bound = a.length - a.length % STEP;
        int i = 0;
        for (; i < bound; i += STEP) {
            IntVector va = IntVector.fromByteArray(INTS, a, i, ByteOrder.LITTLE_ENDIAN);
            IntVector vb = IntVector.fromByteArray(INTS, b, i, ByteOrder.LITTLE_ENDIAN);
            sum0 = sum0.add(unsignedByte(va, 0).mul(unsignedByte(vb, 0)));
            sum1 = sum1.add(unsignedByte(va, 8).mul(unsignedByte(vb, 8)));
            sum2 = sum2.add(unsignedByte(va, 16).mul(unsignedByte(vb, 16)));
            sum3 = sum3.add(va.lanewise(VectorOperators.LSHR, 24).mul(vb.lanewise(VectorOperators.LSHR, 24)));
        }
        int result = sum0.add(sum1).add(sum2.add(sum3)).reduceLanes(VectorOperators.ADD);
        for (; i < a.length; i++) {
            result += (a[i] & 0xff) * (b[i] & 0xff);
        }
        return result;
    }

    private static IntVector unsignedByte(IntVector lanes, int shift) {
        return lanes.lanewise(VectorOperators.LSHR, shift).and(0xff);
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
