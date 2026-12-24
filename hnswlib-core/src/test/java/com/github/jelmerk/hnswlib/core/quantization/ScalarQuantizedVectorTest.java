package com.github.jelmerk.hnswlib.core.quantization;

import org.github.jamm.MemoryMeter;
import org.junit.jupiter.api.Test;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.is;

class ScalarQuantizedVectorTest {

    private final MemoryMeter meter = MemoryMeter.builder().build();

    @Test
    void reportsTheHeapMemoryItUses() {
        for (int length : new int[] { 0, 1, 7, 96, 768 }) {
            ScalarQuantizedVector vector = new ScalarQuantizedVector(new byte[length], 0.5f, 1f);

            assertThat(vector.ramBytesUsed(), is(meter.measureDeep(vector)));
        }
    }
}
