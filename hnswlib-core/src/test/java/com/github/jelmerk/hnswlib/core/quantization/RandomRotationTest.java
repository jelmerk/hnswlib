package com.github.jelmerk.hnswlib.core.quantization;

import org.junit.jupiter.api.Test;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.closeTo;
import static org.hamcrest.Matchers.is;

class RandomRotationTest {

    @Test
    void rotatesToKnownValues() {
        float[] rotated = RandomRotation.create(5, 42L).rotate(new float[] { 1f, -2f, 3f, 0.5f, -1.5f });

        assertThat(bits(rotated), is(new int[] { -1073043825, -1082010363, 1078886771, -1091945345, 1053492598 }));
    }

    @Test
    void rotatesManyDimensionsToKnownValues() {
        float[] vector = new float[64];
        for (int i = 0; i < vector.length; i++) {
            vector[i] = (i % 7) - 3f;
        }
        float[] rotated = RandomRotation.create(64, 7L).rotate(vector);

        assertThat(bits(new float[] { rotated[0], rotated[1], rotated[31], rotated[63] }),
                is(new int[] { -1058999425, -1072589926, 1054970756, -1071588759 }));
    }

    @Test
    void preservesTheLengthOfVectors() {
        float[] vector = new float[16];
        for (int i = 0; i < vector.length; i++) {
            vector[i] = i - 8f;
        }

        assertThat(norm(RandomRotation.create(16, 7L).rotate(vector)), closeTo(norm(vector), 1e-4));
    }

    @Test
    void isTheSameForTheSameSeed() {
        float[] vector = { 0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f };

        assertThat(RandomRotation.create(8, 3L).rotate(vector), is(RandomRotation.create(8, 3L).rotate(vector)));
    }

    private static int[] bits(float[] values) {
        int[] result = new int[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = Float.floatToIntBits(values[i]);
        }
        return result;
    }

    private static double norm(float[] vector) {
        double sum = 0;
        for (float value : vector) {
            sum += (double) value * value;
        }
        return Math.sqrt(sum);
    }
}
