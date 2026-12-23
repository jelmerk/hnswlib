package com.github.jelmerk.hnswlib.core.bruteforce;

import com.github.jelmerk.hnswlib.core.DistanceFunctions;
import com.github.jelmerk.hnswlib.core.TestItem;
import org.github.jamm.MemoryMeter;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.closeTo;

class BruteForceIndexRamUsageTest {

    private static final int DIMENSIONS = 32;

    private final MemoryMeter meter = MemoryMeter.builder().build();

    @Test
    void populatedIndexMatchesMeasuredMemory() throws InterruptedException {
        BruteForceIndex<String, float[], TestItem, Float> index = newIndex();
        index.addAll(randomItems(5_000));
        assertMatchesMeasured(index);
    }

    @Test
    void indexWithRemovedItemsMatchesMeasuredMemory() throws InterruptedException {
        BruteForceIndex<String, float[], TestItem, Float> index = newIndex();
        List<TestItem> items = randomItems(5_000);
        index.addAll(items);
        for (int i = 0; i < 1_000; i++) {
            index.remove(items.get(i).id(), 0);
        }
        assertMatchesMeasured(index);
    }

    @Test
    void indexWithItemsRemovedAtHighVersionsMatchesMeasuredMemory() throws InterruptedException {
        BruteForceIndex<String, float[], TestItem, Float> index = newIndex();
        List<TestItem> items = randomItems(5_000);
        index.addAll(items);
        for (int i = 0; i < 1_000; i++) {
            index.remove(items.get(i).id(), 1_000 + i);
        }
        assertMatchesMeasured(index);
    }

    private void assertMatchesMeasured(BruteForceIndex<String, float[], TestItem, Float> index) {
        double measured = meter.measureDeep(index);
        assertThat((double) index.ramBytesUsed(), closeTo(measured, measured * 0.01));
    }

    private static BruteForceIndex<String, float[], TestItem, Float> newIndex() {
        return BruteForceIndex.newBuilder(DIMENSIONS, DistanceFunctions.FLOAT_EUCLIDEAN_DISTANCE).build();
    }

    private static List<TestItem> randomItems(int count) {
        Random random = new Random(42);
        List<TestItem> items = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            float[] vector = new float[DIMENSIONS];
            for (int j = 0; j < DIMENSIONS; j++) {
                vector[j] = random.nextFloat();
            }
            items.add(new TestItem("item-" + i, vector));
        }
        return items;
    }
}
