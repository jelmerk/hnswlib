package com.github.jelmerk.hnswlib.core;

/**
 * An object that can report how much heap memory it uses.
 * <p>
 * Items stored in an index can implement this interface to report their own size. Otherwise the index estimates it
 * from the item's id and vector.
 */
public interface Accountable {

    /**
     * Returns the approximate number of bytes of heap memory used by this object, including the objects it references.
     *
     * @return the approximate memory usage in bytes
     */
    long ramBytesUsed();
}
