package com.github.jelmerk.hnswlib.core.quantization;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.greaterThanOrEqualTo;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.lessThan;
import static org.hamcrest.Matchers.lessThanOrEqualTo;
import static org.junit.jupiter.api.Assertions.assertThrows;

class ScalarQuantizerTest {

    private final float[] vector = { 1f, -2f, 3f, 0.5f, -1.5f };

    @Test
    void encodesRotatedVectorsToKnownCodes() {
        ScalarQuantizedVector code = ScalarQuantizer.create(-2f, 3f, 5, RandomRotation.create(5, 42L)).encode(vector);

        assertThat(code.code(), is(new byte[] { 0, 50, -1, 79, 122 }));
        assertThat(Float.floatToIntBits(code.scale()), is(1017159841));
        assertThat(Float.floatToIntBits(code.correction()), is(-1056093137));
    }

    @Test
    void encodesVectorsThatAreNotRotatedToKnownCodes() {
        ScalarQuantizedVector code = ScalarQuantizer.create(-2f, 3f, 5, null).encode(vector);

        assertThat(code.code(), is(new byte[] { -103, 0, -1, 127, 26 }));
        assertThat(Float.floatToIntBits(code.correction()), is(-1052790662));
    }

    @Test
    void fitsTheRangeOfAllValues() {
        List<float[]> vectors = Arrays.asList(new float[] { -1f, 2f }, new float[] { 0.5f, 4f });

        ScalarQuantizer quantizer = ScalarQuantizer.fit(vectors, 1, null);

        assertThat(quantizer.minimum(), is(-1f));
        assertThat(quantizer.maximum(), is(4f));
        assertThat(quantizer.dimensions(), is(2));
    }

    @Test
    void fitsARangeWithinTheValues() {
        List<float[]> vectors = gaussianVectors(200, 32);

        ScalarQuantizer full = ScalarQuantizer.fit(vectors, 1, null);
        ScalarQuantizer fitted = ScalarQuantizer.fit(vectors, null);

        assertThat(fitted.minimum(), greaterThanOrEqualTo(full.minimum()));
        assertThat(fitted.maximum(), lessThanOrEqualTo(full.maximum()));
        assertThat(fitted.maximum() - fitted.minimum(), lessThan(full.maximum() - full.minimum()));
    }

    @Test
    void approximatesTheInnerProductOfNearbyVectors() {
        Random random = new Random(3);
        List<float[]> vectors = gaussianVectors(200, 64);
        ScalarQuantizer quantizer = ScalarQuantizer.fit(vectors, RandomRotation.create(64, 1L));

        double error = 0;
        for (float[] u : vectors) {
            float[] v = new float[u.length];
            for (int i = 0; i < u.length; i++) {
                v[i] = u[i] + (float) random.nextGaussian() * 0.05f;
            }
            float exact = 1 - dot(u, v);
            float approximate = ScalarQuantizedDistances.INNER_PRODUCT.distance(quantizer.encode(u), quantizer.encode(v));
            error += Math.abs(exact - approximate);
        }

        assertThat(error / vectors.size(), lessThan(0.2));
    }

    @Test
    void rejectsAVectorWithADifferentNumberOfDimensions() {
        ScalarQuantizer quantizer = ScalarQuantizer.create(-1f, 1f, 3, null);

        assertThrows(IllegalArgumentException.class, () -> quantizer.encode(new float[] { 1f, 2f }));
    }

    @Test
    void rejectsARotationWithADifferentNumberOfDimensions() {
        assertThrows(IllegalArgumentException.class,
                () -> ScalarQuantizer.create(-1f, 1f, 3, RandomRotation.create(4, 1L)));
    }

    @Test
    void rejectsFittingOnNoVectors() {
        assertThrows(IllegalArgumentException.class,
                () -> ScalarQuantizer.fit(Collections.<float[]>emptyList(), null));
    }

    private static List<float[]> gaussianVectors(int count, int dimensions) {
        Random random = new Random(42);
        List<float[]> vectors = new ArrayList<>();
        for (int i = 0; i < count; i++) {
            float[] vector = new float[dimensions];
            for (int j = 0; j < dimensions; j++) {
                vector[j] = (float) random.nextGaussian();
            }
            vectors.add(vector);
        }
        return vectors;
    }

    private static float dot(float[] u, float[] v) {
        float sum = 0;
        for (int i = 0; i < u.length; i++) {
            sum += u[i] * v[i];
        }
        return sum;
    }
}
