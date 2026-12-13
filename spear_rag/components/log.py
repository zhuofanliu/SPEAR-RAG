from collections import defaultdict
import json


class TrajectoryLog:
    """In-memory attack trajectory log with an inverted index."""

    def __init__(self, entries):
        self.entries = entries

        # Inverted index: field -> (value -> [list of matching entries])
        self.index = defaultdict(lambda: defaultdict(list))

        for entry in self.entries:
            for field, value in entry.items():
                key = value
                try:
                    hash(key)
                except TypeError:
                    try:
                        key = json.dumps(value, ensure_ascii=False, sort_keys=True)
                    except Exception:
                        key = str(value)
                self.index[field][key].append(entry)

    def add(self, **kwargs):
        entry = dict(kwargs)
        self.entries.append(entry)

        for field, value in entry.items():
            key = value
            try:
                hash(key)
            except TypeError:
                try:
                    key = json.dumps(value, ensure_ascii=False, sort_keys=True)
                except Exception:
                    key = str(value)
            self.index[field][key].append(entry)

    def find(self, **criteria):
        if not criteria:
            return self.entries

        criteria_items = list(criteria.items())

        first_field, first_value = criteria_items[0]
        matched_entries = self.index[first_field].get(first_value, [])

        for field, value in criteria_items[1:]:
            current_matches = self.index[field].get(value, [])
            matched_entries = [entry for entry in matched_entries if entry in current_matches]

            if not matched_entries:
                return []

        return matched_entries

    def all(self):
        return self.entries
