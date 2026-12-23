package com.github.jelmerk.hnswlib.core.util;

import com.github.jelmerk.hnswlib.core.Accountable;
import com.github.jelmerk.hnswlib.core.Item;
import com.github.jelmerk.hnswlib.core.SparseVector;

import java.lang.management.ManagementFactory;
import java.lang.management.PlatformManagedObject;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.util.Optional;
import java.util.UUID;

/**
 * Estimates the heap memory used by objects, taking the layout of the running JVM into account.
 */
public final class RamUsage {

    /**
     * Size of an object reference.
     */
    public static final int REFERENCE_BYTES;

    /**
     * Size of an object header.
     */
    public static final int OBJECT_HEADER_BYTES;

    /**
     * Size of an array header, including the length field.
     */
    public static final int ARRAY_HEADER_BYTES;

    /**
     * Alignment of objects on the heap.
     */
    public static final int OBJECT_ALIGNMENT;

    private static final int HASH_MAP_NODE_BYTES;

    private static final boolean COMPACT_STRINGS;

    private static final ClassValue<Optional<Field>> OPEN_ADDRESSING_KEYS = new ClassValue<Optional<Field>>() {
        @Override
        protected Optional<Field> computeValue(Class<?> type) {
            try {
                Field field = type.getDeclaredField("keys");
                field.setAccessible(true);
                return Optional.of(field);
            } catch (ReflectiveOperationException | RuntimeException e) {
                return Optional.empty();
            }
        }
    };

    private static final ClassValue<Long> SHALLOW_SIZES = new ClassValue<Long>() {
        @Override
        protected Long computeValue(Class<?> type) {
            return computeShallowSizeOfInstance(type);
        }
    };

    static {
        boolean is64Bit = System.getProperty("sun.arch.data.model", System.getProperty("os.arch", ""))
                .contains("64");

        boolean compressedOops = false;
        boolean compressedClassPointers = false;
        int alignment = 8;

        if (is64Bit) {
            boolean smallHeap = Runtime.getRuntime().maxMemory() < 32L * 1024 * 1024 * 1024;
            compressedOops = booleanVmOption("UseCompressedOops", smallHeap);
            compressedClassPointers = booleanVmOption("UseCompressedClassPointers", compressedOops);
            alignment = intVmOption("ObjectAlignmentInBytes", 8);
        }

        REFERENCE_BYTES = is64Bit && !compressedOops ? 8 : 4;
        OBJECT_HEADER_BYTES = is64Bit ? (compressedClassPointers ? 12 : 16) : 8;
        ARRAY_HEADER_BYTES = (int) align(OBJECT_HEADER_BYTES + Integer.BYTES, 8);
        OBJECT_ALIGNMENT = alignment;
        HASH_MAP_NODE_BYTES = (int) alignObjectSize(OBJECT_HEADER_BYTES + Integer.BYTES + 3L * REFERENCE_BYTES);
        COMPACT_STRINGS = hasField(String.class, "coder");
    }

    private RamUsage() {
    }

    /**
     * Rounds a size up to the object alignment.
     *
     * @param size size in bytes
     * @return aligned size in bytes
     */
    public static long alignObjectSize(long size) {
        return align(size, OBJECT_ALIGNMENT);
    }

    /**
     * Returns the size of an array of primitives.
     *
     * @param length number of elements
     * @param elementBytes size of a single element
     * @return size in bytes
     */
    public static long sizeOfArray(int length, int elementBytes) {
        return alignObjectSize(ARRAY_HEADER_BYTES + (long) length * elementBytes);
    }

    /**
     * Returns the size of an {@code int[]}.
     *
     * @param length number of elements
     * @return size in bytes
     */
    public static long sizeOfIntArray(int length) {
        return sizeOfArray(length, Integer.BYTES);
    }

    /**
     * Returns the size of an array of references, excluding the referenced objects.
     *
     * @param length number of elements
     * @return size in bytes
     */
    public static long sizeOfObjectArray(int length) {
        return sizeOfArray(length, REFERENCE_BYTES);
    }

    /**
     * Returns the size of an instance of a class, excluding the objects it references.
     *
     * @param type the class
     * @return size in bytes
     */
    public static long shallowSizeOfInstance(Class<?> type) {
        return SHALLOW_SIZES.get(type);
    }

    /**
     * Returns the size of the table and entry objects of a {@link java.util.HashMap} or
     * {@link java.util.concurrent.ConcurrentHashMap}, excluding the map object, keys and values.
     *
     * @param size number of entries
     * @return size in bytes
     */
    public static long sizeOfHashMapEntries(int size) {
        int length = 16;
        while (size > length / 4 * 3) {
            length <<= 1;
        }
        return sizeOfObjectArray(length) + (long) size * HASH_MAP_NODE_BYTES;
    }

    /**
     * Returns the size of an Eclipse Collections open addressing map with object keys and primitive values, such as
     * {@code ObjectIntHashMap}, excluding the keys. Reads the length of the map's key array, or estimates it from the
     * number of entries when the array cannot be read.
     *
     * @param map the map
     * @param size number of entries
     * @param valueBytes size of a single primitive value
     * @return size in bytes
     */
    public static long sizeOfOpenAddressingMap(Object map, int size, int valueBytes) {
        int length = openAddressingTableLength(map, size);
        return shallowSizeOfInstance(map.getClass()) + sizeOfObjectArray(length) + sizeOfArray(length, valueBytes);
    }

    private static int openAddressingTableLength(Object map, int size) {
        Object keys = readOpenAddressingKeys(map);
        if (keys instanceof Object[]) {
            return ((Object[]) keys).length;
        }
        int length = 16;
        while (size > length / 2) {
            length <<= 1;
        }
        return length;
    }

    /**
     * Returns the size of an item stored in an index. Uses {@link Accountable#ramBytesUsed()} when the item implements
     * it. Otherwise adds the shallow size of the item to the sizes of its id and vector, which are only counted when
     * they are of a recognized type: primitive arrays, {@link SparseVector}, {@link String}, boxed primitives and
     * {@link UUID}.
     *
     * @param item the item
     * @return size in bytes
     */
    public static long sizeOfItem(Item<?, ?> item) {
        if (item == null) {
            return 0;
        }
        if (item instanceof Accountable) {
            return ((Accountable) item).ramBytesUsed();
        }
        return shallowSizeOfInstance(item.getClass()) + sizeOfKnownObject(item.id()) + sizeOfKnownObject(item.vector());
    }

    /**
     * Returns the size of an object of a recognized type, including the objects it references. Recognized types are
     * primitive arrays, {@link SparseVector}, {@link String}, boxed primitives, {@link UUID} and {@link Accountable}.
     *
     * @param obj the object
     * @return size in bytes, or 0 for null and objects of other types
     */
    public static long sizeOfKnownObject(Object obj) {
        if (obj == null) {
            return 0;
        } else if (obj instanceof Accountable) {
            return ((Accountable) obj).ramBytesUsed();
        } else if (obj instanceof float[]) {
            return sizeOfArray(((float[]) obj).length, Float.BYTES);
        } else if (obj instanceof double[]) {
            return sizeOfArray(((double[]) obj).length, Double.BYTES);
        } else if (obj instanceof int[]) {
            return sizeOfArray(((int[]) obj).length, Integer.BYTES);
        } else if (obj instanceof long[]) {
            return sizeOfArray(((long[]) obj).length, Long.BYTES);
        } else if (obj instanceof short[]) {
            return sizeOfArray(((short[]) obj).length, Short.BYTES);
        } else if (obj instanceof char[]) {
            return sizeOfArray(((char[]) obj).length, Character.BYTES);
        } else if (obj instanceof byte[]) {
            return sizeOfArray(((byte[]) obj).length, Byte.BYTES);
        } else if (obj instanceof boolean[]) {
            return sizeOfArray(((boolean[]) obj).length, 1);
        } else if (obj instanceof String) {
            return sizeOfString((String) obj);
        } else if (obj instanceof SparseVector) {
            SparseVector<?> vector = (SparseVector<?>) obj;
            return shallowSizeOfInstance(SparseVector.class)
                    + sizeOfKnownObject(vector.indices())
                    + sizeOfKnownObject(vector.values());
        } else if (obj instanceof Integer || obj instanceof Long || obj instanceof Short || obj instanceof Byte
                || obj instanceof Float || obj instanceof Double || obj instanceof Character
                || obj instanceof Boolean || obj instanceof UUID) {
            return shallowSizeOfInstance(obj.getClass());
        } else {
            return 0;
        }
    }

    private static Object readOpenAddressingKeys(Object map) {
        Optional<Field> keys = OPEN_ADDRESSING_KEYS.get(map.getClass());
        if (!keys.isPresent()) {
            return null;
        }
        try {
            return keys.get().get(map);
        } catch (IllegalAccessException e) {
            return null;
        }
    }

    private static long sizeOfString(String str) {
        int length = str.length();
        long valueBytes;
        if (COMPACT_STRINGS) {
            valueBytes = sizeOfArray(isLatin1(str) ? length : length * 2, Byte.BYTES);
        } else {
            valueBytes = sizeOfArray(length, Character.BYTES);
        }
        return shallowSizeOfInstance(String.class) + valueBytes;
    }

    private static boolean isLatin1(String str) {
        for (int i = 0; i < str.length(); i++) {
            if (str.charAt(i) > 0xFF) {
                return false;
            }
        }
        return true;
    }

    private static long computeShallowSizeOfInstance(Class<?> type) {
        long size = OBJECT_HEADER_BYTES;
        for (Class<?> c = type; c != null; c = c.getSuperclass()) {
            for (Field field : c.getDeclaredFields()) {
                if (!Modifier.isStatic(field.getModifiers())) {
                    size += sizeOfField(field.getType());
                }
            }
        }
        return alignObjectSize(size);
    }

    private static int sizeOfField(Class<?> type) {
        if (type == long.class || type == double.class) {
            return 8;
        } else if (type == int.class || type == float.class) {
            return 4;
        } else if (type == short.class || type == char.class) {
            return 2;
        } else if (type == byte.class || type == boolean.class) {
            return 1;
        } else {
            return REFERENCE_BYTES;
        }
    }

    private static long align(long size, int alignment) {
        return (size + alignment - 1) / alignment * alignment;
    }

    private static boolean hasField(Class<?> type, String name) {
        try {
            type.getDeclaredField(name);
            return true;
        } catch (NoSuchFieldException | SecurityException e) {
            return false;
        }
    }

    private static boolean booleanVmOption(String name, boolean defaultValue) {
        String value = vmOption(name);
        return value == null ? defaultValue : Boolean.parseBoolean(value);
    }

    private static int intVmOption(String name, int defaultValue) {
        String value = vmOption(name);
        try {
            return value == null ? defaultValue : Integer.parseInt(value);
        } catch (NumberFormatException e) {
            return defaultValue;
        }
    }

    @SuppressWarnings("unchecked")
    private static String vmOption(String name) {
        try {
            Class<? extends PlatformManagedObject> beanType = (Class<? extends PlatformManagedObject>)
                    Class.forName("com.sun.management.HotSpotDiagnosticMXBean");
            Object bean = ManagementFactory.getPlatformMXBean(beanType);
            Method getVmOption = beanType.getMethod("getVMOption", String.class);
            Object option = getVmOption.invoke(bean, name);
            Method getValue = option.getClass().getMethod("getValue");
            return String.valueOf(getValue.invoke(option));
        } catch (ReflectiveOperationException | RuntimeException | LinkageError e) {
            return null;
        }
    }
}
