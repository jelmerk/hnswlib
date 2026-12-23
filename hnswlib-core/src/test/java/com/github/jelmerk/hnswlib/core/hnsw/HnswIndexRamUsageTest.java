package com.github.jelmerk.hnswlib.core.hnsw;

import com.github.jelmerk.hnswlib.core.DistanceFunctions;
import com.github.jelmerk.hnswlib.core.TestItem;
import org.github.jamm.MemoryMeter;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.hamcrest.CoreMatchers.is;
import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.closeTo;
import static org.hamcrest.Matchers.greaterThan;

class HnswIndexRamUsageTest {

    private static final int DIMENSIONS = 32;

    private final MemoryMeter meter = MemoryMeter.builder().build();

    @Test
    void emptyIndexMatchesMeasuredMemory() {
        assertMatchesMeasured(newIndex(10_000));
    }

    @Test
    void populatedIndexMatchesMeasuredMemory() throws InterruptedException {
        HnswIndex<String, float[], TestItem, Float> index = newIndex(5_000);
        index.addAll(randomItems(5_000));
        assertMatchesMeasured(index);
    }

    @Test
    void indexWithRemovedItemsMatchesMeasuredMemory() throws InterruptedException {
        HnswIndex<String, float[], TestItem, Float> index = newIndex(5_000);
        List<TestItem> items = randomItems(5_000);
        index.addAll(items);
        for (int i = 0; i < 1_000; i++) {
            index.remove(items.get(i).id(), 0);
        }
        assertMatchesMeasured(index);
    }

    @Test
    void loadedIndexMatchesMeasuredMemory() throws InterruptedException, IOException {
        HnswIndex<String, float[], TestItem, Float> index = newIndex(5_000);
        index.addAll(randomItems(5_000));

        ByteArrayOutputStream out = new ByteArrayOutputStream();
        index.save(out);

        HnswIndex<String, float[], TestItem, Float> loaded = HnswIndex.load(new ByteArrayInputStream(out.toByteArray()));
        assertMatchesMeasured(loaded);
    }

    @Test
    void exactViewReportsIndexMemory() throws InterruptedException {
        HnswIndex<String, float[], TestItem, Float> index = newIndex(1_000);
        index.addAll(randomItems(1_000));
        assertThat(index.asExactIndex().ramBytesUsed(), is(index.ramBytesUsed()));
    }

    @Test
    void memoryGrowsWithItems() throws InterruptedException {
        HnswIndex<String, float[], TestItem, Float> index = newIndex(1_000);
        long empty = index.ramBytesUsed();
        index.addAll(randomItems(1_000));
        assertThat(index.ramBytesUsed(), greaterThan(empty));
    }

    private void assertMatchesMeasured(HnswIndex<String, float[], TestItem, Float> index) {
        double measured = meter.measureDeep(index);
        assertThat((double) index.ramBytesUsed(), closeTo(measured, measured * 0.05));
    }

    private static HnswIndex<String, float[], TestItem, Float> newIndex(int maxItemCount) {
        return HnswIndex.newBuilder(DIMENSIONS, DistanceFunctions.FLOAT_EUCLIDEAN_DISTANCE, maxItemCount)
                .withM(16)
                .withRemoveEnabled()
                .build();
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
