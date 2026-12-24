package com.github.jelmerk.hnswlib.jdk17;

import java.util.Random;

import com.github.jelmerk.hnswlib.core.quantization.ScalarQuantizedDistances;
import com.github.jelmerk.hnswlib.core.quantization.ScalarQuantizedVector;
import org.junit.jupiter.api.Test;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.is;

class Jdk17ScalarQuantizedDistancesTest {

    private final Random random = new Random(11);

    @Test
    void computesTheSameEuclideanDistanceAsTheScalarKernel() {
        for (int length = 0; length <= 100; length++) {
            ScalarQuantizedVector u = code(length);
            ScalarQuantizedVector v = code(length);

            assertThat(Jdk17ScalarQuantizedDistances.EUCLIDEAN_DISTANCE.distance(u, v),
                    is(ScalarQuantizedDistances.EUCLIDEAN_DISTANCE.distance(u, v)));
        }
    }

    @Test
    void computesTheSameInnerProductAsTheScalarKernel() {
        for (int length = 0; length <= 100; length++) {
            ScalarQuantizedVector u = code(length);
            ScalarQuantizedVector v = code(length);

            assertThat(Jdk17ScalarQuantizedDistances.INNER_PRODUCT.distance(u, v),
                    is(ScalarQuantizedDistances.INNER_PRODUCT.distance(u, v)));
        }
    }

    private ScalarQuantizedVector code(int length) {
        byte[] code = new byte[length];
        random.nextBytes(code);
        return new ScalarQuantizedVector(code, random.nextFloat(), random.nextFloat());
    }
}
