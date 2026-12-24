package com.github.jelmerk.hnswlib.core.quantization;

import java.io.Serializable;
import java.util.Random;

/**
 * A random orthogonal matrix, the same for the same number of dimensions and seed.
 */
public final class RandomRotation implements Serializable {

    private static final long serialVersionUID = 1L;

    private final int dimensions;

    private final float[] matrix;

    private RandomRotation(int dimensions, float[] matrix) {
        this.dimensions = dimensions;
        this.matrix = matrix;
    }

    /**
     * Creates the rotation for {@code dimensions} and {@code seed} by orthonormalizing a matrix of standard normal
     * values with the modified Gram-Schmidt process.
     *
     * @param dimensions number of rows and columns
     * @param seed seed of the random values
     * @return the rotation
     */
    public static RandomRotation create(int dimensions, long seed) {
        Random random = new Random(seed);
        double[][] rows = new double[dimensions][dimensions];
        for (int i = 0; i < dimensions; i++) {
            for (int j = 0; j < dimensions; j++) {
                rows[i][j] = random.nextGaussian();
            }
        }

        for (int i = 0; i < dimensions; i++) {
            double[] row = rows[i];
            for (int j = 0; j < i; j++) {
                double[] previous = rows[j];
                double dot = 0d;
                for (int k = 0; k < dimensions; k++) {
                    dot += row[k] * previous[k];
                }
                for (int k = 0; k < dimensions; k++) {
                    row[k] -= dot * previous[k];
                }
            }
            double sumOfSquares = 0d;
            for (int k = 0; k < dimensions; k++) {
                sumOfSquares += row[k] * row[k];
            }
            double norm = Math.sqrt(sumOfSquares);
            for (int k = 0; k < dimensions; k++) {
                row[k] /= norm;
            }
        }

        float[] matrix = new float[dimensions * dimensions];
        for (int i = 0; i < dimensions; i++) {
            for (int j = 0; j < dimensions; j++) {
                matrix[i * dimensions + j] = (float) rows[i][j];
            }
        }
        return new RandomRotation(dimensions, matrix);
    }

    /**
     * Returns the number of rows and columns.
     *
     * @return the number of dimensions
     */
    public int dimensions() {
        return dimensions;
    }

    /**
     * Multiplies {@code vector} by the matrix.
     *
     * @param vector vector with {@link #dimensions()} values
     * @return the rotated vector
     */
    public float[] rotate(float[] vector) {
        float[] result = new float[dimensions];
        for (int row = 0; row < dimensions; row++) {
            int offset = row * dimensions;
            float sum = 0f;
            for (int column = 0; column < dimensions; column++) {
                sum += matrix[offset + column] * vector[column];
            }
            result[row] = sum;
        }
        return result;
    }
}
