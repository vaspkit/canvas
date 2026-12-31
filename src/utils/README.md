# Elapsed time formatting

[format_elapsed_time](time.py) converts elapsed wall time in seconds to a
display string. Keep the numeric value for timing comparisons. Run this
source example from the repository root.

```python
from runpy import run_path

format_elapsed_time = run_path("src/utils/time.py")["format_elapsed_time"]

print(format_elapsed_time(125.4))  # 02m 05.40s (125.40 s)
```

![Elapsed time — Elapsed time, Duration, Short duration, Seconds, Longer duration, Formatted time](figures/utils_1.svg)

<details>
<summary>Show detailed workflow</summary>

```mermaid
flowchart TD
    accDescr: Durations of at least one minute retain the total seconds in parentheses.
    A["Read elapsed seconds"] --> B{"Less than 60 seconds?"}
    B -->|Yes| C["Show seconds to two decimal places"]
    B -->|No| D["Split into hours, minutes and seconds"]
    D --> E{"At least one hour?"}
    E -->|Yes| F["Show hours, minutes and seconds"]
    E -->|No| G["Show minutes and seconds"]
    F --> H["Append total seconds in parentheses"]
    G --> H
```

</details>
