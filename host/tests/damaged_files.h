#pragma once

/* damaged_files.cpp: files that are damaged, or made with bad intent, are refused. */
void DamagedFilesAreRefused(void (*check)(bool ok, const char* what));
/* A program of its own (ps2host_tests --worker-fails): an error on the drawing worker reaches the main thread. Ends it: 0 good. */
int DrawingWorkerFails();
