package digit_classification.experiments;

import java.util.ArrayList;

/**
 * Minimal key/value container to replace Map when constructing model parameters.
 */
public final class ParameterSet {
	private final ArrayList<String> keys = new ArrayList<>();
	private final ArrayList<Object> values = new ArrayList<>();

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

	public Object get(String key) {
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
