package com.github.jelmerk.hnswlib.jdk17;

import java.lang.management.ManagementFactory;

import com.github.jelmerk.hnswlib.core.DistanceFunction;
import com.sun.management.HotSpotDiagnosticMXBean;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * Collection of distance functions only available on JDK 17. They use the preferred vector size of the platform.
 */
public final class Jdk17DistanceFunctions {

    private static final VectorSpecies<Float> FLOATS = FloatVector.SPECIES_PREFERRED;

    private static final int LANES = FLOATS.length();

    private static final boolean HAS_FMA = hasFma();

    private Jdk17DistanceFunctions() {
    }

    static float innerProduct(float[] u, float[] v) {
        FloatVector acc0 = FloatVector.zero(FLOATS);
        FloatVector acc1 = FloatVector.zero(FLOATS);
        FloatVector acc2 = FloatVector.zero(FLOATS);
        FloatVector acc3 = FloatVector.zero(FLOATS);
        int i = 0;
        int unrolledBound = u.length - u.length % (4 * LANES);
        for (; i < unrolledBound; i += 4 * LANES) {
            acc0 = fma(load(u, i), load(v, i), acc0);
            acc1 = fma(load(u, i + LANES), load(v, i + LANES), acc1);
            acc2 = fma(load(u, i + 2 * LANES), load(v, i + 2 * LANES), acc2);
            acc3 = fma(load(u, i + 3 * LANES), load(v, i + 3 * LANES), acc3);
        }
        for (int bound = FLOATS.loopBound(u.length); i < bound; i += LANES) {
            acc0 = fma(load(u, i), load(v, i), acc0);
        }
        float dot = acc0.add(acc1).add(acc2.add(acc3)).reduceLanes(VectorOperators.ADD);
        for (; i < u.length; i++) {
            dot += u[i] * v[i];
        }
        return 1 - dot;
    }

    static float cosineDistance(float[] u, float[] v) {
        FloatVector dot0 = FloatVector.zero(FLOATS);
        FloatVector dot1 = FloatVector.zero(FLOATS);
        FloatVector normU0 = FloatVector.zero(FLOATS);
        FloatVector normU1 = FloatVector.zero(FLOATS);
        FloatVector normV0 = FloatVector.zero(FLOATS);
        FloatVector normV1 = FloatVector.zero(FLOATS);
        int i = 0;
        int unrolledBound = u.length - u.length % (2 * LANES);
        for (; i < unrolledBound; i += 2 * LANES) {
            FloatVector u0 = load(u, i);
            FloatVector v0 = load(v, i);
            FloatVector u1 = load(u, i + LANES);
            FloatVector v1 = load(v, i + LANES);
            dot0 = fma(u0, v0, dot0);
            dot1 = fma(u1, v1, dot1);
            normU0 = fma(u0, u0, normU0);
            normU1 = fma(u1, u1, normU1);
            normV0 = fma(v0, v0, normV0);
            normV1 = fma(v1, v1, normV1);
        }
        for (int bound = FLOATS.loopBound(u.length); i < bound; i += LANES) {
            FloatVector u0 = load(u, i);
            FloatVector v0 = load(v, i);
            dot0 = fma(u0, v0, dot0);
            normU0 = fma(u0, u0, normU0);
            normV0 = fma(v0, v0, normV0);
        }
        float dot = dot0.add(dot1).reduceLanes(VectorOperators.ADD);
        float normU = normU0.add(normU1).reduceLanes(VectorOperators.ADD);
        float normV = normV0.add(normV1).reduceLanes(VectorOperators.ADD);
        for (; i < u.length; i++) {
            dot += u[i] * v[i];
            normU += u[i] * u[i];
            normV += v[i] * v[i];
        }
        return 1 - dot / (float) (Math.sqrt(normU) * Math.sqrt(normV));
    }

    static float euclideanDistance(float[] u, float[] v) {
        FloatVector acc0 = FloatVector.zero(FLOATS);
        FloatVector acc1 = FloatVector.zero(FLOATS);
        FloatVector acc2 = FloatVector.zero(FLOATS);
        FloatVector acc3 = FloatVector.zero(FLOATS);
        int i = 0;
        int unrolledBound = u.length - u.length % (4 * LANES);
        for (; i < unrolledBound; i += 4 * LANES) {
            FloatVector diff0 = load(u, i).sub(load(v, i));
            FloatVector diff1 = load(u, i + LANES).sub(load(v, i + LANES));
            FloatVector diff2 = load(u, i + 2 * LANES).sub(load(v, i + 2 * LANES));
            FloatVector diff3 = load(u, i + 3 * LANES).sub(load(v, i + 3 * LANES));
            acc0 = fma(diff0, diff0, acc0);
            acc1 = fma(diff1, diff1, acc1);
            acc2 = fma(diff2, diff2, acc2);
            acc3 = fma(diff3, diff3, acc3);
        }
        for (int bound = FLOATS.loopBound(u.length); i < bound; i += LANES) {
            FloatVector diff = load(u, i).sub(load(v, i));
            acc0 = fma(diff, diff, acc0);
        }
        float sum = acc0.add(acc1).add(acc2.add(acc3)).reduceLanes(VectorOperators.ADD);
        for (; i < u.length; i++) {
            float diff = u[i] - v[i];
            sum += diff * diff;
        }
        return (float) Math.sqrt(sum);
    }

    static float manhattanDistance(float[] u, float[] v) {
        FloatVector acc0 = FloatVector.zero(FLOATS);
        FloatVector acc1 = FloatVector.zero(FLOATS);
        FloatVector acc2 = FloatVector.zero(FLOATS);
        FloatVector acc3 = FloatVector.zero(FLOATS);
        int i = 0;
        int unrolledBound = u.length - u.length % (4 * LANES);
        for (; i < unrolledBound; i += 4 * LANES) {
            acc0 = acc0.add(load(u, i).sub(load(v, i)).abs());
            acc1 = acc1.add(load(u, i + LANES).sub(load(v, i + LANES)).abs());
            acc2 = acc2.add(load(u, i + 2 * LANES).sub(load(v, i + 2 * LANES)).abs());
            acc3 = acc3.add(load(u, i + 3 * LANES).sub(load(v, i + 3 * LANES)).abs());
        }
        for (int bound = FLOATS.loopBound(u.length); i < bound; i += LANES) {
            acc0 = acc0.add(load(u, i).sub(load(v, i)).abs());
        }
        float sum = acc0.add(acc1).add(acc2.add(acc3)).reduceLanes(VectorOperators.ADD);
        for (; i < u.length; i++) {
            sum += Math.abs(u[i] - v[i]);
        }
        return sum;
    }

    static float canberraDistance(float[] u, float[] v) {
        FloatVector acc0 = FloatVector.zero(FLOATS);
        FloatVector acc1 = FloatVector.zero(FLOATS);
        int i = 0;
        int unrolledBound = u.length - u.length % (2 * LANES);
        for (; i < unrolledBound; i += 2 * LANES) {
            acc0 = acc0.add(canberraTerms(load(u, i), load(v, i)));
            acc1 = acc1.add(canberraTerms(load(u, i + LANES), load(v, i + LANES)));
        }
        for (int bound = FLOATS.loopBound(u.length); i < bound; i += LANES) {
            acc0 = acc0.add(canberraTerms(load(u, i), load(v, i)));
        }
        float sum = acc0.add(acc1).reduceLanes(VectorOperators.ADD);
        for (; i < u.length; i++) {
            float denominator = Math.abs(u[i]) + Math.abs(v[i]);
            if (denominator != 0f) {
                sum += Math.abs(u[i] - v[i]) / denominator;
            }
        }
        return sum;
    }

    static float brayCurtisDistance(float[] u, float[] v) {
        FloatVector diff0 = FloatVector.zero(FLOATS);
        FloatVector diff1 = FloatVector.zero(FLOATS);
        FloatVector total0 = FloatVector.zero(FLOATS);
        FloatVector total1 = FloatVector.zero(FLOATS);
        int i = 0;
        int unrolledBound = u.length - u.length % (2 * LANES);
        for (; i < unrolledBound; i += 2 * LANES) {
            FloatVector u0 = load(u, i);
            FloatVector v0 = load(v, i);
            FloatVector u1 = load(u, i + LANES);
            FloatVector v1 = load(v, i + LANES);
            diff0 = diff0.add(u0.sub(v0).abs());
            diff1 = diff1.add(u1.sub(v1).abs());
            total0 = total0.add(u0.add(v0).abs());
            total1 = total1.add(u1.add(v1).abs());
        }
        for (int bound = FLOATS.loopBound(u.length); i < bound; i += LANES) {
            FloatVector u0 = load(u, i);
            FloatVector v0 = load(v, i);
            diff0 = diff0.add(u0.sub(v0).abs());
            total0 = total0.add(u0.add(v0).abs());
        }
        float diff = diff0.add(diff1).reduceLanes(VectorOperators.ADD);
        float total = total0.add(total1).reduceLanes(VectorOperators.ADD);
        for (; i < u.length; i++) {
            diff += Math.abs(u[i] - v[i]);
            total += Math.abs(u[i] + v[i]);
        }
        return diff / total;
    }

    private static FloatVector canberraTerms(FloatVector u, FloatVector v) {
        FloatVector denominator = u.abs().add(v.abs());
        return u.sub(v).abs().div(denominator).blend(0f, denominator.eq(0f));
    }

    private static FloatVector load(float[] array, int offset) {
        return FloatVector.fromArray(FLOATS, array, offset);
    }

    private static FloatVector fma(FloatVector a, FloatVector b, FloatVector acc) {
        return HAS_FMA ? a.fma(b, acc) : a.mul(b).add(acc);
    }

    private static boolean hasFma() {
        try {
            HotSpotDiagnosticMXBean bean = ManagementFactory.getPlatformMXBean(HotSpotDiagnosticMXBean.class);
            return Boolean.parseBoolean(bean.getVMOption("UseFMA").getValue());
        } catch (RuntimeException | LinkageError e) {
            return false;
        }
    }

    static class VectorFloatInnerProduct implements DistanceFunction<float[], Float> {

        private static final long serialVersionUID = 1L;

        @Override
        public Float distance(float[] u, float[] v) {
            return innerProduct(u, v);
        }
    }

    static class VectorFloatCosineDistance implements DistanceFunction<float[], Float> {

        private static final long serialVersionUID = 1L;

        @Override
        public Float distance(float[] u, float[] v) {
            return cosineDistance(u, v);
        }
    }

    static class VectorFloatEuclideanDistance implements DistanceFunction<float[], Float> {

        private static final long serialVersionUID = 1L;

        @Override
        public Float distance(float[] u, float[] v) {
            return euclideanDistance(u, v);
        }
    }

    static class VectorFloatManhattanDistance implements DistanceFunction<float[], Float> {

        private static final long serialVersionUID = 1L;

        @Override
        public Float distance(float[] u, float[] v) {
            return manhattanDistance(u, v);
        }
    }

    static class VectorFloatCanberraDistance implements DistanceFunction<float[], Float> {

        private static final long serialVersionUID = 1L;

        @Override
        public Float distance(float[] u, float[] v) {
            return canberraDistance(u, v);
        }
    }

    static class VectorFloatBrayCurtisDistance implements DistanceFunction<float[], Float> {

        private static final long serialVersionUID = 1L;

        @Override
        public Float distance(float[] u, float[] v) {
            return brayCurtisDistance(u, v);
        }
    }

    /**
     * Calculates the cosine distance.
     */
    public static final DistanceFunction<float[], Float> VECTOR_FLOAT_COSINE_DISTANCE = new VectorFloatCosineDistance();

    /**
     * Calculates the inner product distance.
     */
    public static final DistanceFunction<float[], Float> VECTOR_FLOAT_INNER_PRODUCT = new VectorFloatInnerProduct();

    /**
     * Calculates the euclidean distance.
     */
    public static final DistanceFunction<float[], Float> VECTOR_FLOAT_EUCLIDEAN_DISTANCE = new VectorFloatEuclideanDistance();

    /**
     * Calculates the manhattan distance.
     */
    public static final DistanceFunction<float[], Float> VECTOR_FLOAT_MANHATTAN_DISTANCE = new VectorFloatManhattanDistance();

    /**
     * Calculates the canberra distance.
     */
    public static final DistanceFunction<float[], Float> VECTOR_FLOAT_CANBERRA_DISTANCE = new VectorFloatCanberraDistance();

    /**
     * Calculates the bray curtis distance.
     */
    public static final DistanceFunction<float[], Float> VECTOR_FLOAT_BRAY_CURTIS_DISTANCE = new VectorFloatBrayCurtisDistance();
}
