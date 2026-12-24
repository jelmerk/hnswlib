package com.github.jelmerk.hnswlib.core.quantization;

import org.junit.jupiter.api.Test;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.is;

class ScalarQuantizedDistancesTest {

    @Test
    void computesTheEuclideanDistanceOfUnsignedBytes() {
        ScalarQuantizedVector u = new ScalarQuantizedVector(new byte[] { 0, (byte) 255, 10 }, 0.5f, 0f);
        ScalarQuantizedVector v = new ScalarQuantizedVector(new byte[] { (byte) 255, 0, 13 }, 0.5f, 0f);

        assertThat(ScalarQuantizedDistances.EUCLIDEAN_DISTANCE.distance(u, v),
                is(0.5f * (float) Math.sqrt(255 * 255 * 2 + 9)));
    }

    @Test
    void computesTheInnerProductOfUnsignedBytes() {
        ScalarQuantizedVector u = new ScalarQuantizedVector(new byte[] { (byte) 255, 2 }, 0.5f, 0.25f);
        ScalarQuantizedVector v = new ScalarQuantizedVector(new byte[] { (byte) 255, 3 }, 0.5f, 0.5f);

        assertThat(ScalarQuantizedDistances.INNER_PRODUCT.distance(u, v), is(1 - (0.25f * (255 * 255 + 6) + 0.75f)));
    }
}
