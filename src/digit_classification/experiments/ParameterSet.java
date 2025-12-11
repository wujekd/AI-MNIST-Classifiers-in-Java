/*
 * Lightweight, insertion-ordered parameter bag shared by the sweep harness. Keeps dependencies
 * minimal (no java.util.Map) while still allowing deterministic serialization of hyperparameters
 * into console / CSV logs.
 */
package digit_classification.experiments;

import java.util.ArrayList;

/**
 * Minimal ordered key/value container used by sweeps. Using lists rather than a HashMap avoids
 * iterator allocations when serializing parameters to CSV and preserves insertion order so logs
 * stay stable between runs. Type safety is intentionally loose because hyperparameters may be int,
 * double, enums, etc.
 */
public final class ParameterSet {
	private final ArrayList<String> keys = new ArrayList<>();
	private final ArrayList<Object> values = new ArrayList<>();

	public ParameterSet put(String key, Object value) {
		// Preserve insertion order but allow later calls to override the same key.
		int index = keys.indexOf(key);
		if (index >= 0) {
			values.set(index, value);
		} else {
			keys.add(key);
			values.add(value);
		}
		return this;
    }

	public Object get(String key) {
		// Fails fast when a sweep attempts to read an undefined hyperparameter.
		int index = keys.indexOf(key);
		if (index < 0) {
			throw new IllegalArgumentException("Unknown parameter: " + key);
		}
		return values.get(index);
	}

	public int size() {
		return keys.size();
	}

	public String keyAt(int index) {
		return keys.get(index);
	}

	public Object valueAt(int index) {
		return values.get(index);
	}
}
