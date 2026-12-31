# Find the frame count of an archived Ar run

Run one of the following commands from a copy of this directory.

    python run.py
    canvas --run task.in
    canvas --run task.json
    canvas --task database --database.receipt-index-file index.json --database.formula Ar --database.property-name frame_count

The source receipt comes from the two-frame example in
[single_point_frames_Ar](../single_point_frames_Ar/README.md). The absolute
artifact location was made relative before hashing. The manifest identifies
the material. The requested scalar is 2 at the returned JSON pointer.
This query checks the receipt, not the scientific quality or reproducibility
of a simulation. Full frame data are not part of this small example.
