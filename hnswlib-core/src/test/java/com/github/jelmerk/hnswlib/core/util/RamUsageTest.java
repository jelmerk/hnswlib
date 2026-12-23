package com.github.jelmerk.hnswlib.core.util;

import com.github.jelmerk.hnswlib.core.Accountable;
import com.github.jelmerk.hnswlib.core.Item;
import com.github.jelmerk.hnswlib.core.SparseVector;
import com.github.jelmerk.hnswlib.core.TestItem;
import org.github.jamm.MemoryMeter;
import org.junit.jupiter.api.Test;

import java.util.UUID;

import static org.hamcrest.CoreMatchers.is;
import static org.hamcrest.MatcherAssert.assertThat;

class RamUsageTest {

    private final MemoryMeter meter = MemoryMeter.builder().build();

    @Test
    void sizeOfPrimitiveArrays() {
        for (int length : new int[] { 0, 1, 7, 100 }) {
            assertMatchesMeasured(new float[length]);
            assertMatchesMeasured(new double[length]);
            assertMatchesMeasured(new int[length]);
            assertMatchesMeasured(new long[length]);
            assertMatchesMeasured(new short[length]);
            assertMatchesMeasured(new char[length]);
            assertMatchesMeasured(new byte[length]);
            assertMatchesMeasured(new boolean[length]);
        }
    }

    @Test
    void sizeOfStrings() {
        assertMatchesMeasured("");
        assertMatchesMeasured("item-123456");
        assertMatchesMeasured("中文标识");
    }

    @Test
    void sizeOfBoxedPrimitivesAndUuid() {
        assertMatchesMeasured(Integer.valueOf(1_000_000));
        assertMatchesMeasured(Long.valueOf(1_000_000L));
        assertMatchesMeasured(UUID.randomUUID());
    }

    @Test
    void sizeOfSparseVector() {
        assertMatchesMeasured(new SparseVector<>(new int[] { 1, 5, 9 }, new float[] { 0.1f, 0.2f, 0.3f }));
    }

    @Test
    void sizeOfUnknownObjectIsZero() {
        assertThat(RamUsage.sizeOfKnownObject(new Object()), is(0L));
        assertThat(RamUsage.sizeOfKnownObject(null), is(0L));
    }

    @Test
    void sizeOfItem() {
        TestItem item = new TestItem("item-1", new float[] { 0.1f, 0.2f, 0.3f, 0.4f });
        assertThat(RamUsage.sizeOfItem(item), is(meter.measureDeep(item)));
    }

    @Test
    void sizeOfAccountableItem() {
        assertThat(RamUsage.sizeOfItem(new AccountableItem()), is(12345L));
    }

    @Test
    void sizeOfIntArrayMatchesSizeOfArray() {
        assertThat(RamUsage.sizeOfIntArray(10), is(RamUsage.sizeOfArray(10, Integer.BYTES)));
    }

    private void assertMatchesMeasured(Object obj) {
        assertThat(obj.getClass().getSimpleName(), RamUsage.sizeOfKnownObject(obj), is(meter.measureDeep(obj)));
    }

    static class AccountableItem implements Item<String, float[]>, Accountable {

        private static final long serialVersionUID = 1L;

        @Override
        public String id() {
            return "id";
        }

        @Override
        public float[] vector() {
            return new float[0];
        }

        @Override
        public int dimensions() {
            return 0;
        }

        @Override
        public long ramBytesUsed() {
            return 12345L;
        }
    }
}
