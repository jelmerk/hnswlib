package com.github.jelmerk.hnswlib.core.quantization;

import java.io.Serializable;
import java.util.Arrays;

/**
 * A vector quantized to one byte per dimension by {@link ScalarQuantizer}.
 */
public final class ScalarQuantizedVector implements Serializable {

    private static final long serialVersionUID = 1L;

    private final byte[] code;

    private final float scale;

    private final float correction;

    /**
     * Constructs a new ScalarQuantizedVector.
     *
     * @param code one unsigned byte per dimension
     * @param scale width of one quantization step
     * @param correction per-vector term of the inner product between two codes
     */
    public ScalarQuantizedVector(byte[] code, float scale, float correction) {
        this.code = code;
        this.scale = scale;
        this.correction = correction;
    }

    /**
     * Returns one unsigned byte per dimension.
     *
     * @return the code
     */
    public byte[] code() {
        return code;
    }

    /**
     * Returns the width of one quantization step.
     *
     * @return the scale
     */
    public float scale() {
        return scale;
    }

    /**
     * Returns the per-vector term of the inner product between two codes.
     *
     * @return the correction
     */
    public float correction() {
        return correction;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (o == null || getClass() != o.getClass()) {
            return false;
        }
        ScalarQuantizedVector that = (ScalarQuantizedVector) o;
        return Float.compare(that.scale, scale) == 0
                && Float.compare(that.correction, correction) == 0
                && Arrays.equals(code, that.code);
    }

    @Override
    public int hashCode() {
        int result = Arrays.hashCode(code);
        result = 31 * result + Float.floatToIntBits(scale);
        result = 31 * result + Float.floatToIntBits(correction);
        return result;
    }

    @Override
    public String toString() {
        return "ScalarQuantizedVector{code=" + Arrays.toString(code) + ", scale=" + scale
                + ", correction=" + correction + '}';
    }
}
