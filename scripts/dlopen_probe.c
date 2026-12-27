#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    const char *so_path = (argc > 1) ? argv[1] : "./target/release/libvidstab.so.1.1";
    int require_no_gomp = 1;
    if (argc > 2 && strcmp(argv[2], "--allow-gomp") == 0) {
        require_no_gomp = 0;
    }

    void *handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", so_path, dlerror());
        return 1;
    }

    const char *required_syms[] = {
        "VS_OK", "VS_ERROR", "VS_ERROR_TYPE", "VS_WARN_TYPE", "VS_INFO_TYPE", "VS_MSG_TYPE",
        "vs_malloc", "vs_realloc", "vs_zalloc", "vs_free", "vs_log", "vs_log_level", "vs_strdup",
        "vsFrameInfoInit", "vsGetPlaneWidthSubS", "vsGetPlaneHeightSubS",
        "vsFrameIsNull", "vsFrameNull", "vsFramesEqual",
        "vsFrameAllocate", "vsFrameCopy", "vsFrameCopyPlane", "vsFrameFillFromBuffer", "vsFrameFree",
        "vsMotionDetectGetDefaultConfig", "vsMotionDetectGetConfig", "vsMotionDetectGetFrameInfo",
        "vsMotionDetectInit", "vsMotionDetection", "vsMotionDetectionCleanup",
        "vsPrepareFile", "vsReadFileVersion", "vsReadFromFile", "vsReadLocalMotionsFile",
        "vsReadOldTransforms", "vsRestoreLocalmotions", "vsStoreLocalmotions", "vsWriteToFile",
        "vsTransformGetDefaultConfig", "vsTransformGetConfig",
        "vsTransformGetSrcFrameInfo", "vsTransformGetDestFrameInfo",
        "vsTransformDataInit", "vsTransformDataCleanup",
        "vsTransformationsInit", "vsTransformationsCleanup",
        "vsPreprocessTransforms", "vsLowPassTransforms",
        "vsLocalmotions2Transforms", "vsMotionsToTransform", "vsSimpleMotionsToTransform",
        "vsTransformPrepare", "vsGetNextTransform", "vsDoTransform", "vsTransformFinish",
        "vsGradientDescent", "vsCalcAngle", "vsArrayToTransform", "vsTransformToArray",
        "vs_vector_init", "vs_vector_fini", "vs_vector_size", "vs_vector_get",
        "vs_vector_set", "vs_vector_set_dup", "vs_vector_append", "vs_vector_append_dup",
        "vs_vector_del", "vs_vector_zero", "vs_vector_resize", "vs_vector_filter", "vs_vector_concat",
        "vs_array", "vs_array_new", "vs_array_free", "vs_array_copy", "vs_array_zero",
        "vs_array_scale", "vs_array_plus", "vs_array_swap", "vs_array_print",
        NULL
    };

    int missing = 0;
    for (int i = 0; required_syms[i] != NULL; i++) {
        dlerror();
        void *sym = dlsym(handle, required_syms[i]);
        const char *err = dlerror();
        if (err || !sym) {
            fprintf(stderr, "MISSING symbol: %s (%s)\n", required_syms[i], err ? err : "null");
            missing++;
        }
    }

    int found_gomp = 0;
    FILE *maps = fopen("/proc/self/maps", "r");
    if (maps) {
        char line[1024];
        while (fgets(line, sizeof(line), maps)) {
            if (strstr(line, "libgomp")) {
                fprintf(stderr, "FOUND libgomp in /proc/self/maps: %s", line);
                found_gomp = 1;
            }
        }
        fclose(maps);
    }

    dlclose(handle);

    if (missing > 0) {
        fprintf(stderr, "FAIL: %d missing symbols\n", missing);
        return 2;
    }
    if (require_no_gomp && found_gomp) {
        fprintf(stderr, "FAIL: libgomp.so was loaded\n");
        return 3;
    }

    printf("PASS: %s loaded cleanly, all 74 vs* + 6 VS_* symbols resolved, libgomp=%s\n",
           so_path, found_gomp ? "present" : "absent");
    return 0;
}
