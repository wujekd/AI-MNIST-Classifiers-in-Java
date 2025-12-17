package digit_classification.experiments;

import java.util.ArrayList;

/**
 * Minimal ordered key/value container used by sweeps.
 * Type safety is intentionally loose because hyperparameters may be int, double, enums, etc.
 */
public final class ParameterSet {
	private final ArrayList<String> keys = new ArrayList<>();    // Parameter names in insertion order
	private final ArrayList<Object> values = new ArrayList<>();  // Parameter values aligned with keys

	/**
	 * Adds or updates a parameter, returning this for method chaining.
	 */
	public ParameterSet put(String key, Object value) {
		int index = keys.indexOf(key);
		if (index >= 0) {
			values.set(index, value);
		} else {
			keys.add(key);
			values.add(value);
		}
		return this;
    }

	/**
	 * Retrieves a parameter value by key, throwing if not found.
	 */
	public Object get(String key) {
		int index = keys.indexOf(key);
		if (index < 0) {
			throw new IllegalArgumentException("Unknown parameter: " + key);
		}
		return values.get(index);
	}

	/**
	 * Returns the number of parameters stored.
	 */
	public int size() {
		return keys.size();
	}

	/**
	 * Returns the key at the given index.
	 */
	public String keyAt(int index) {
		return keys.get(index);
	}

	/**
	 * Returns the value at the given index.
	 */
	public Object valueAt(int index) {
		return values.get(index);
	}
}
