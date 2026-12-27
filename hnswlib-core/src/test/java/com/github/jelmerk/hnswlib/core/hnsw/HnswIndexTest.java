package com.github.jelmerk.hnswlib.core.hnsw;

import com.github.jelmerk.hnswlib.core.*;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.*;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.BeforeEach;

import static org.hamcrest.CoreMatchers.*;
import static org.hamcrest.MatcherAssert.assertThat;
import static org.junit.jupiter.api.Assertions.assertThrows;

class HnswIndexTest {

    private HnswIndex<String, float[], TestItem, Float> index;

    private final int maxItemCount = 100;
    private final int m = 12;
    private final int efConstruction = 250;
    private final int ef = 20;
    private final int dimensions = 2;
    private final DistanceFunction<float[], Float> distanceFunction = DistanceFunctions.FLOAT_COSINE_DISTANCE;
    private final ObjectSerializer<String> itemIdSerializer = new JavaObjectSerializer<>();
    private final ObjectSerializer<TestItem> itemSerializer = new JavaObjectSerializer<>();

    private final TestItem item1 = new TestItem("1", new float[] { 0.0110f, 0.2341f }, 10);
    private final TestItem item2 = new TestItem("2", new float[] { 0.2300f, 0.3891f }, 10);
    private final TestItem item3 = new TestItem("3", new float[] { 0.4300f, 0.9891f }, 10);

    @BeforeEach
    void setUp() {
        index = HnswIndex
                    .newBuilder(dimensions, distanceFunction, maxItemCount)
                    .withCustomSerializers(itemIdSerializer, itemSerializer)
                    .withM(m)
                    .withEfConstruction(efConstruction)
                    .withEf(ef)
                    .withRemoveEnabled()
                    .build();
    }

    @Test
    void returnDimensions() {
        assertThat(index.getDimensions(), is(dimensions));
    }

    @Test
    void returnM() {
        assertThat(index.getM(), is(m));
    }

    @Test
    void rejectMBelowMinimum() {
        for (int invalidM : new int[] { 1, 0, -1 }) {
            assertThrows(IllegalArgumentException.class, () ->
                    HnswIndex.newBuilder(dimensions, distanceFunction, maxItemCount).withM(invalidM));
        }
    }

    @Test
    void addItemWithMinimumM() {
        HnswIndex<String, float[], TestItem, Float> smallIndex = HnswIndex
                .newBuilder(dimensions, distanceFunction, maxItemCount)
                .withM(2)
                .build();

        assertThat(smallIndex.add(item1), is(true));
    }

    @Test
    void returnEf() {
        assertThat(index.getEf(), is(ef));
    }

    @Test
    void changeEf() {
        int newEfValue = 999;
        index.setEf(newEfValue);
        assertThat(index.getEf(), is(newEfValue));
    }

    @Test
    void returnEfConstruction() {
        assertThat(index.getEfConstruction(), is(efConstruction));
    }

    @Test
    void returnMaxItemCount() {
        assertThat(index.getMaxItemCount(), is(maxItemCount));
    }

    @Test
    void returnDistanceFunction() {
        assertThat(index.getDistanceFunction(), is(sameInstance(distanceFunction)));
    }

    @Test
    void returnsItemIdSerializer() { assertThat(index.getItemIdSerializer(), is(sameInstance(itemIdSerializer))); }

    @Test
    void returnsItemSerializer() { assertThat(index.getItemSerializer(), is(sameInstance(itemSerializer))); }

    @Test
    void returnsSize() {
        assertThat(index.size(), is(0));
        index.add(item1);
        assertThat(index.size(), is(1));
    }

    @Test
    void addAndGet() {
        assertThat(index.get(item1.id()), is(Optional.empty()));
        index.add(item1);
        assertThat(index.get(item1.id()), is(Optional.of(item1)));
    }

    @Test
    void addAndContains() {
        assertThat(index.contains(item1.id()), is(false));
        index.add(item1);
        assertThat(index.contains(item1.id()), is(true));
    }

    @Test
    void returnsItems() {
        assertThat(index.items().isEmpty(), is(true));
        index.add(item1);
        assertThat(index.items().size(), is(1));
        assertThat(index.items(), hasItems(item1));
    }

    @Test
    void removeItem() {
        index.add(item1);

        assertThat(index.remove(item1.id(), item1.version()), is(true));

        assertThat(index.size(), is(0));
        assertThat(index.items().size(), is(0));
        assertThat(index.get(item1.id()), is(Optional.empty()));

        assertThat(index.asExactIndex().size(), is(0));
        assertThat(index.asExactIndex().items().size(), is(0));
        assertThat(index.asExactIndex().get(item1.id()), is(Optional.empty()));
    }

    @Test
    void addNewerItem() {
        TestItem newerItem = new TestItem(item1.id(), new float[] { 0.f, 0.f }, item1.version() + 1);

        index.add(item1);
        index.add(newerItem);

        assertThat(index.size(), is(1));
        assertThat(index.get(item1.id()), is(Optional.of(newerItem)));
    }

    @Test
    void addOlderItem() {
        TestItem olderItem = new TestItem(item1.id(), new float[] { 0.f, 0.f }, item1.version() - 1);

        index.add(item1);
        index.add(olderItem);

        assertThat(index.size(), is(1));
        assertThat(index.get(item1.id()), is(Optional.of(item1)));
    }

    @Test
    void removeUnknownItem() {
        assertThat(index.remove("foo", 0), is(false));
    }

    @Test
    void removeWithOldVersionIgnored() {
        index.add(item1);

        assertThat(index.remove(item1.id(), item1.version() - 1), is(false));
        assertThat(index.size(), is(1));
    }

    @Test
    void findNearest() throws InterruptedException {
        index.addAll(Arrays.asList(item1, item2, item3));

        List<SearchResult<TestItem, Float>> nearest = index.findNearest(item1.vector(), 10);

        assertThat(nearest, is(Arrays.asList(
                SearchResult.create(item1, 0f),
                SearchResult.create(item3, 0.06521261f),
                SearchResult.create(item2, 0.11621308f)
        )));
    }

    @Test
    void findNeighbors() throws InterruptedException {
        index.addAll(Arrays.asList(item1, item2, item3));

        List<SearchResult<TestItem, Float>> nearest = index.findNeighbors(item1.id(), 10);

        assertThat(nearest, is(Arrays.asList(
                SearchResult.create(item3, 0.06521261f),
                SearchResult.create(item2, 0.11621308f)
        )));
    }

    @Test
    void addAllCallsProgressListener() throws InterruptedException {
        List<ProgressUpdate> updates = new ArrayList<>();

        index.addAll(Arrays.asList(item1, item2, item3), 1,
                (workDone, max) -> updates.add(new ProgressUpdate(workDone, max)), 2);

        assertThat(updates, is(Arrays.asList(
                new ProgressUpdate(2, 3),
                new ProgressUpdate(3, 3)  // emitted because its the last element
        )));
    }

    @Test
    void saveAndLoadIndex() throws IOException {
        ByteArrayOutputStream in = new ByteArrayOutputStream();

        index.add(item1);

        index.save(in);

        HnswIndex<String, float[], TestItem, Float> loadedIndex =
                HnswIndex.load(new ByteArrayInputStream(in.toByteArray()));

        assertThat(loadedIndex.size(), is(1));
    }

    @Test
    void loadIndexWithoutKnowingItsType() throws IOException {
        ByteArrayOutputStream in = new ByteArrayOutputStream();

        index.add(item1);

        index.save(in);

        Index<String, float[], TestItem, Float> loadedIndex = Index.load(new ByteArrayInputStream(in.toByteArray()));

        assertThat(loadedIndex, instanceOf(HnswIndex.class));
        assertThat(loadedIndex.size(), is(1));
    }

    @Test
    void emptyIndexIsImmutable() {
        HnswIndex<String, float[], TestItem, Float> index = HnswIndex.empty();

        assertThrows(
                UnsupportedOperationException.class,
                () -> index.add(item1),
                "Index should be immutable"
        );

        assertThat(index.size(), is(0));
        assertThat(index.getDimensions(), is(0));
    }

    @Test
    void releasesIdLocksAfterConcurrentAdds() throws Exception {
        HnswIndex<String, float[], TestItem, Float> concurrentIndex = HnswIndex
                .newBuilder(dimensions, distanceFunction, 10_000)
                .withRemoveEnabled()
                .build();

        Random random = new Random(42);
        List<TestItem> items = new ArrayList<>();
        for (int version = 0; version < 20; version++) {
            for (int id = 0; id < 100; id++) {
                items.add(new TestItem(String.valueOf(id), new float[] { random.nextFloat(), random.nextFloat() }, version));
            }
        }
        Collections.shuffle(items, random);

        concurrentIndex.addAll(items, 8, NullProgressListener.INSTANCE, Integer.MAX_VALUE);

        java.lang.reflect.Field locksField = HnswIndex.class.getDeclaredField("locks");
        locksField.setAccessible(true);
        assertThat(((Map<?, ?>) locksField.get(concurrentIndex)).isEmpty(), is(true));
        assertThat(concurrentIndex.size(), is(100));
    }
}
