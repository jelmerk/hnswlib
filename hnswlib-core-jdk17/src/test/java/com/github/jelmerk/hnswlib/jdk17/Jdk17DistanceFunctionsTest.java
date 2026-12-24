package com.github.jelmerk.hnswlib.jdk17;

import com.github.jelmerk.hnswlib.core.DistanceFunction;
import com.github.jelmerk.hnswlib.core.DistanceFunctions;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.closeTo;

public class Jdk17DistanceFunctionsTest {

    private static final int[] DIMENSIONS = { 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 66, 100, 128, 129, 768, 1000 };

    private final Random random = new Random(42);

    private final float[] floatVector1 = createRandomVector(66);
    private final float[] floatVector2 = createRandomVector(66);

    private final float[] sharedZerosVector1 = new float[] { 0f, 1f, 0f, 2f, 0f, 0f, 0f, 0f, 3f, 0f, 1f, 0f, 0f, 0f, 0f, 0f, 2f, 1f };
    private final float[] sharedZerosVector2 = new float[] { 0f, 2f, 0f, 2f, 0f, 0f, 0f, 1f, 1f, 0f, 3f, 0f, 0f, 0f, 0f, 0f, 1f, 1f };

    @Test
    void cosineDistance() {
        assertMatchesScalar(DistanceFunctions.FLOAT_COSINE_DISTANCE, Jdk17DistanceFunctions.VECTOR_FLOAT_COSINE_DISTANCE);
    }

    @Test
    void innerProduct() {
        assertMatchesScalar(DistanceFunctions.FLOAT_INNER_PRODUCT, Jdk17DistanceFunctions.VECTOR_FLOAT_INNER_PRODUCT);
    }

    @Test
    void euclideanDistance() {
        assertMatchesScalar(DistanceFunctions.FLOAT_EUCLIDEAN_DISTANCE, Jdk17DistanceFunctions.VECTOR_FLOAT_EUCLIDEAN_DISTANCE);
    }

    @Test
    void manhattanDistance() {
        assertMatchesScalar(DistanceFunctions.FLOAT_MANHATTAN_DISTANCE, Jdk17DistanceFunctions.VECTOR_FLOAT_MANHATTAN_DISTANCE);
    }

    @Test
    void canberraDistance() {
        assertMatchesScalar(DistanceFunctions.FLOAT_CANBERRA_DISTANCE, Jdk17DistanceFunctions.VECTOR_FLOAT_CANBERRA_DISTANCE);
    }

    @Test
    void canberraDistanceWithSharedZeros() {
        float expected = DistanceFunctions.FLOAT_CANBERRA_DISTANCE.distance(sharedZerosVector1, sharedZerosVector2);
        float actual = Jdk17DistanceFunctions.VECTOR_FLOAT_CANBERRA_DISTANCE.distance(sharedZerosVector1, sharedZerosVector2);

        assertThat((double) actual, closeTo(expected, 1e-4));
    }

    @Test
    void brayCurtisDistance() {
        assertMatchesScalar(DistanceFunctions.FLOAT_BRAY_CURTIS_DISTANCE, Jdk17DistanceFunctions.VECTOR_FLOAT_BRAY_CURTIS_DISTANCE);
    }

    private void assertMatchesScalar(DistanceFunction<float[], Float> scalar, DistanceFunction<float[], Float> vector) {
        for (int dimensions : DIMENSIONS) {
            float[] u = createRandomVector(dimensions);
            float[] v = createRandomVector(dimensions);

            float expected = scalar.distance(u, v);
            float actual = vector.distance(u, v);

            assertThat("dimensions " + dimensions, (double) actual, closeTo(expected, 1e-4 * Math.max(1, Math.abs(expected))));
        }
    }

    @Test
    @Disabled
    void performance() {

        int numCompares = 100_000_000;

        List<Pair<DistanceFunction<float[], Float>, DistanceFunction<float[], Float>>> pairs = new ArrayList<>();

        pairs.add(new Pair<>("inner product", DistanceFunctions.FLOAT_INNER_PRODUCT, Jdk17DistanceFunctions.VECTOR_FLOAT_INNER_PRODUCT));
        pairs.add(new Pair<>("cosine", DistanceFunctions.FLOAT_COSINE_DISTANCE, Jdk17DistanceFunctions.VECTOR_FLOAT_COSINE_DISTANCE));
        pairs.add(new Pair<>("euclidean", DistanceFunctions.FLOAT_EUCLIDEAN_DISTANCE, Jdk17DistanceFunctions.VECTOR_FLOAT_EUCLIDEAN_DISTANCE));
        pairs.add(new Pair<>("manhattan", DistanceFunctions.FLOAT_MANHATTAN_DISTANCE, Jdk17DistanceFunctions.VECTOR_FLOAT_MANHATTAN_DISTANCE));
        pairs.add(new Pair<>("bray curtis", DistanceFunctions.FLOAT_BRAY_CURTIS_DISTANCE, Jdk17DistanceFunctions.VECTOR_FLOAT_BRAY_CURTIS_DISTANCE));
        pairs.add(new Pair<>("canberra", DistanceFunctions.FLOAT_CANBERRA_DISTANCE, Jdk17DistanceFunctions.VECTOR_FLOAT_CANBERRA_DISTANCE));

        for (Pair<DistanceFunction<float[], Float>, DistanceFunction<float[], Float>> pair : pairs) {

            long timeA = time(floatVector1, floatVector2, pair.a, numCompares);
            long timeB = time(floatVector1, floatVector2, pair.b, numCompares);

            System.out.printf("%s - a: %d, b: %d, single core improvement: %d %n", pair.name, timeA, timeB, timeA  - timeB);

        }
    }

    private <TVector, TDistance> long time(TVector floatVector1,
                                           TVector floatVector2,
                                           DistanceFunction<TVector, TDistance> function,
                                           int numOps) {
        long start = System.currentTimeMillis();

        for (int i = 0; i < numOps; i++) {
            function.distance(floatVector1, floatVector2);
        }
        long end = System.currentTimeMillis();
        return end - start;
    }

    private float[] createRandomVector(int size) {
        float[] result = new float[size];

        for (int i = 0; i < size; i++) {
            result[i] = 1 - random.nextFloat(2f);
        }

        return result;
    }

    static class Pair<A, B> {
        String name;
        A a;
        B b;

        Pair(String name, A a, B b) {
            this.name = name;
            this.a = a;
            this.b = b;
        }
    }
}
