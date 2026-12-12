"""MuscleDecode prototype: muscle identification and boundary delineation on paediatric
whole-body T1 MRI. Everything runs in memory; case data is never written to disk except
inside a temporary directory that is deleted immediately (only the TotalSegmentator
cross-check needs one; point TMPDIR to a RAM disk such as /dev/shm on the server)."""
