package com.github.jelmerk.hnswlib.core.quantization;

import java.io.Serializable;
import java.util.Arrays;
import java.util.Collection;

/**
 * Quantizes vectors to one byte per dimension.
 * <p>
 * A value {@code v}, after an optional random rotation, is stored as step {@code q = round((v - minimum) / scale)},
 * clamped to 0 to 255, so it is approximated by {@code minimum + scale · q} with rounding error
 * {@code e = v - minimum - scale · q}. The inner product of two vectors is then approximated by
 * {@code scale² · Σ qa · qb + ca + cb}, where {@code c = Σ minimum · (v - minimum / 2) + Σ e · scale · q} is the
 * correction of each vector. The first sum accounts exactly for the terms of the inner product that involve the
 * minimum, the second approximates the cross terms of rounding error and steps with the vector's own steps.
 */
public final class ScalarQuantizer implements Serializable {

    private static final long serialVersionUID = 1L;

    private final float minimum;

    private final float maximum;

    private final int dimensions;

    private final RandomRotation rotation;

    private final float scale;

    private ScalarQuantizer(float minimum, float maximum, int dimensions, RandomRotation rotation) {
        this.minimum = minimum;
        this.maximum = maximum;
        this.dimensions = dimensions;
        this.rotation = rotation;
        this.scale = maximum > minimum ? (maximum - minimum) / 255f : 1f;
    }

    /**
     * Creates a quantizer with a known range.
     *
     * @param minimum lower end of the range
     * @param maximum upper end of the range
     * @param dimensions number of dimensions of the vectors
     * @param rotation rotation applied to vectors before they are quantized, or null
     * @return the quantizer
     */
    public static ScalarQuantizer create(float minimum, float maximum, int dimensions, RandomRotation rotation) {
        if (rotation != null && rotation.dimensions() != dimensions) {
            throw new IllegalArgumentException("Rotation has " + rotation.dimensions()
                    + " dimensions but the vectors have " + dimensions + " dimensions.");
        }
        return new ScalarQuantizer(minimum, maximum, dimensions, rotation);
    }

    /**
     * Fits a quantizer on a sample of vectors. The range covers {@code 1 - 1 / (d + 1)} of the values, centered on
     * the median, for vectors with {@code d} dimensions.
     *
     * @param vectors the sample
     * @param rotation rotation applied to vectors before they are quantized, or null
     * @return the quantizer
     */
    public static ScalarQuantizer fit(Collection<float[]> vectors, RandomRotation rotation) {
        int dimensions = dimensions(vectors);
        return fit(vectors, 1 - 1d / (dimensions + 1), rotation);
    }

    /**
     * Fits a quantizer on a sample of vectors.
     *
     * @param vectors the sample
     * @param confidenceInterval share of values that falls within the range, centered on the median
     * @param rotation rotation applied to vectors before they are quantized, or null
     * @return the quantizer
     */
    public static ScalarQuantizer fit(Collection<float[]> vectors, double confidenceInterval, RandomRotation rotation) {
        if (confidenceInterval <= 0 || confidenceInterval > 1) {
            throw new IllegalArgumentException("Confidence interval must be greater than 0 and at most 1.");
        }

        int dimensions = dimensions(vectors);

        float[] values = new float[vectors.size() * dimensions];
        int offset = 0;
        for (float[] vector : vectors) {
            if (vector.length != dimensions) {
                throw new IllegalArgumentException("All vectors must have " + dimensions + " dimensions.");
            }
            float[] rotated = rotation == null ? vector : rotation.rotate(vector);
            System.arraycopy(rotated, 0, values, offset, dimensions);
            offset += dimensions;
        }
        Arrays.sort(values);

        double lower = (1 - confidenceInterval) / 2;
        float minimum = values[(int) Math.floor(lower * (values.length - 1))];
        float maximum = values[(int) Math.ceil((1 - lower) * (values.length - 1))];

        return create(minimum, maximum, dimensions, rotation);
    }

    /**
     * Returns the lower end of the range.
     *
     * @return the minimum
     */
    public float minimum() {
        return minimum;
    }

    /**
     * Returns the upper end of the range.
     *
     * @return the maximum
     */
    public float maximum() {
        return maximum;
    }

    /**
     * Returns the number of dimensions of the vectors.
     *
     * @return the number of dimensions
     */
    public int dimensions() {
        return dimensions;
    }

    /**
     * Returns the rotation applied to vectors before they are quantized, or null.
     *
     * @return the rotation
     */
    public RandomRotation rotation() {
        return rotation;
    }

    /**
     * Encodes a vector.
     *
     * @param vector vector with {@link #dimensions()} values
     * @return the code
     */
    public ScalarQuantizedVector encode(float[] vector) {
        if (vector.length != dimensions) {
            throw new IllegalArgumentException("Vector has " + vector.length
                    + " dimensions but the quantizer was fitted on vectors with " + dimensions + " dimensions.");
        }

        float[] values = rotation == null ? vector : rotation.rotate(vector);
        byte[] code = new byte[dimensions];
        double correction = 0d;
        for (int i = 0; i < dimensions; i++) {
            float value = values[i];
            float offset = value - minimum;
            int step = Math.min(255, Math.max(0, Math.round(offset / scale)));
            float quantized = scale * step;
            code[i] = (byte) step;
            correction += minimum * (value - minimum / 2) + (offset - quantized) * quantized;
        }
        return new ScalarQuantizedVector(code, scale, (float) correction);
    }

    private static int dimensions(Collection<float[]> vectors) {
        if (vectors.isEmpty()) {
            throw new IllegalArgumentException("Cannot fit a quantizer on no vectors.");
        }
        return vectors.iterator().next().length;
    }
}
