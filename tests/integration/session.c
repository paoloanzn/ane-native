#include <ane/ane.h>
#include <dirent.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#define MUST(x)                                                                                    \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "line %d: %s: %s\n", __LINE__, #x, e.message);                         \
            goto failed;                                                                           \
        }                                                                                          \
    } while (0)
static ane_status close_session(ane_session **session, ane_error *error) {
    ane_session *owned = *session;
    *session = NULL;
    return ane_close(owned, error);
}
static int check_device(void) {
    ane_error e = {0};
    ane_device device;
    MUST(ane_probe(&device, &e) == ANE_OK);
    printf("ANE cores: %u\n", device.cores);
    ane_topology topology;
    MUST(ane_probe_topology(NULL, &e) == ANE_ARGUMENT);
    MUST(ane_probe_topology(&topology, &e) == ANE_OK);
    MUST(topology.engines > 0 && topology.cores == device.cores && topology.architecture[0]);
    printf("framework topology: architecture %s, engines %u, cores %u\n", topology.architecture,
           topology.engines, topology.cores);
    return 0;
failed:
    return 1;
}

static int check_invalid_open(void) {
    ane_session *s = NULL;
    ane_error e = {0};
    ane_setup_times times = {7, 11};
    ane_matmul bad_matrices[] = {{0, 1, 1, 0, 0},
                                 {1, SIZE_MAX, 1, 0, 0},
                                 {1024, 1024, 1024, 0, 0},
                                 {16, 16, 16, -1, 0},
                                 {16, 16, 16, 0, 2}};
    for (size_t i = 0; i < sizeof bad_matrices / sizeof bad_matrices[0]; ++i) {
        MUST(ane_open_matmul(&bad_matrices[i], &s, &times, &e) == ANE_ARGUMENT);
        MUST(s == NULL && times.compile_ns == 0 && times.load_ns == 0);
    }
    MUST(ane_open_matmul(NULL, &s, NULL, NULL) == ANE_ARGUMENT);
    MUST(ane_inspect_request(NULL, NULL, &e) == ANE_ARGUMENT);
    return 0;
failed:
    ane_close(s, NULL);
    return 1;
}

static int check_names(ane_session *s) {
    ane_error e = {0};
    const ane_procedure *entry = ane_procedure_info(s, 0);
    MUST(ane_procedure_count(s) == 1 && entry && entry->id == 0);
    MUST(!strcmp(ane_procedure_info(s, 0)->name, "main") && !ane_procedure_info(s, 1));
    size_t index = SIZE_MAX;
    MUST(ane_find_procedure(s, "main", &index, &e) == ANE_OK && index == 0);
    MUST(ane_find_procedure(s, "Main", &index, &e) == ANE_ARGUMENT && index == SIZE_MAX);
    MUST(ane_find_tensor(s, ANE_INPUT, "x", &index, &e) == ANE_OK && index == 0);
    MUST(ane_find_tensor(s, ANE_OUTPUT, "x", &index, &e) == ANE_ARGUMENT && index == SIZE_MAX);
    const ane_tensor *output = ane_info(s, ANE_OUTPUT, 0);
    MUST(output && ane_find_tensor(s, ANE_OUTPUT, output->name, &index, &e) == ANE_OK &&
         index == 0);
    MUST(ane_find_tensor(NULL, ANE_INPUT, "x", &index, &e) == ANE_ARGUMENT && index == SIZE_MAX);
    MUST(ane_find_tensor(s, ANE_INPUT, NULL, &index, &e) == ANE_ARGUMENT && index == SIZE_MAX);
    MUST(ane_find_procedure(s, "main", NULL, NULL) == ANE_ARGUMENT);
    MUST(ane_select_procedure(s, 1, &e) == ANE_ARGUMENT);
    MUST(ane_select_procedure(s, 0, &e) == ANE_OK);
    MUST(ane_evaluate_linked(s, NULL, 1, &e) == ANE_ARGUMENT);
    const ane_tensor *t = ane_info(s, ANE_INPUT, 0);
    MUST(t && t->elements == 16 * 3 * 65 && !ane_info(s, ANE_INPUT, 1));
    printf("%s %zux%zux%zu row=%zu plane=%zu batch=%zu\n", t->name, t->channels, t->height,
           t->width, t->row_bytes, t->plane_bytes, t->batch_bytes);
    return 0;
failed:
    return 1;
}

static int check_evaluations(ane_session *s) {
    enum { N = 16 * 3 * 65 };
    ane_error e = {0};
    float x[N] = {0}, y[N];
    MUST(ane_evaluate(s, &e) == ANE_STATE);
    MUST(ane_read(s, 0, y, N, &e) == ANE_STATE);
    MUST(ane_write(s, 0, x, N - 1, &e) == ANE_ARGUMENT);
    for (int epoch = 0; epoch < 12; epoch++) {
        for (int i = 0; i < N; i++)
            x[i] = (float)((i * 73 + epoch * 101) % 509 - 254) * 0.0625f;
        MUST(ane_write(s, 0, x, N, &e) == ANE_OK);
        MUST(ane_read(s, 0, y, N, &e) == ANE_STATE);
        MUST(ane_evaluate(s, &e) == ANE_OK);
        MUST(ane_read(s, 0, y, N, &e) == ANE_OK);
        for (int i = 0; i < N; i++)
            MUST(y[i] == (x[i] > 0 ? x[i] : 0));
    }
    uint16_t raw[N], out[N];
    for (int i = 0; i < N; i++)
        raw[i] = (uint16_t)((i % 3 ? 0 : 0x8000) | 0x3800 | (i % 1024));
    MUST(ane_write_f16(s, 0, raw, N, &e) == ANE_OK);
    MUST(ane_evaluate(s, &e) == ANE_OK);
    MUST(ane_read_f16(s, 0, out, N, &e) == ANE_OK);
    for (int i = 0; i < N; i++)
        MUST(out[i] == ((raw[i] & 0x8000) ? 0 : raw[i]));
    return 0;
failed:
    return 1;
}

static int check_session_lifecycle(void) {
    static const char mil[] =
        "program(1.3) { func main<ios18>(tensor<fp16,[1,16,3,65]> x) {\n"
        " tensor<fp16,[1,16,3,65]> y = relu(x=x)[name=string(\"c_relu\")];\n} -> (y); }";
    ane_program p = {.mil = mil, .bytes = sizeof mil - 1};
    ane_session *s = NULL, *other = NULL;
    ane_error e = {0};
    ane_setup_times times = {0};
    MUST(ane_open(&p, &s, &times, &e) == ANE_OK);
    MUST(s && times.compile_ns && times.load_ns);
    if (check_names(s) || check_evaluations(s))
        goto failed;
    MUST(ane_open(&p, &other, NULL, &e) == ANE_STAGE && !other);
    MUST(close_session(&s, &e) == ANE_OK);
    MUST(ane_open(&p, &s, NULL, &e) == ANE_OK);
    MUST(close_session(&s, &e) == ANE_OK);
    MUST(ane_close(NULL, &e) == ANE_OK);
    ane_weight w = {"../not-a-weight", mil, sizeof mil};
    p.weights = &w;
    p.weight_count = 1;
    MUST(ane_open(&p, &s, NULL, &e) == ANE_ARGUMENT && !s);
    puts("12 changed inputs: all 37440 values match");
    return 0;
failed:
    ane_close(other, NULL);
    ane_close(s, NULL);
    return 1;
}

static int find_stage_dir(const char *needle, char *out, size_t out_size) {
    char tmp[4096];
    size_t len = confstr(_CS_DARWIN_USER_TEMP_DIR, tmp, sizeof tmp);
    if (!len || len > sizeof tmp)
        return 0;
    DIR *d = opendir(tmp);
    if (!d)
        return 0;
    int found = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.')
            continue;
        char dir[4096], mil[4096], buf[512];
        int n = snprintf(dir, sizeof dir, "%s/%s", tmp, ent->d_name);
        if (n <= 0 || (size_t)n >= sizeof dir)
            continue;
        n = snprintf(mil, sizeof mil, "%s/model.mil", dir);
        if (n <= 0 || (size_t)n >= sizeof mil)
            continue;
        FILE *f = fopen(mil, "rb");
        if (!f)
            continue;
        size_t got = fread(buf, 1, sizeof buf - 1, f);
        fclose(f);
        buf[got] = 0;
        if (strstr(buf, needle)) {
            if ((size_t)snprintf(out, out_size, "%s", dir) < out_size)
                found = 1;
            break;
        }
    }
    closedir(d);
    return found;
}

static int remove_stage_dir(const char *dir) {
    DIR *d = opendir(dir);
    if (!d)
        return 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (!strcmp(ent->d_name, ".") || !strcmp(ent->d_name, ".."))
            continue;
        char path[4096];
        int n = snprintf(path, sizeof path, "%s/%s", dir, ent->d_name);
        if (n > 0 && (size_t)n < sizeof path)
            unlink(path);
    }
    closedir(d);
    return rmdir(dir) == 0;
}

static int leak_in_child(const ane_program *p) {
    pid_t pid = fork();
    if (pid < 0)
        return 0;
    if (pid == 0) {
        ane_session *leaked = NULL;
        ane_error ce = {0};
        _exit(ane_open(p, &leaked, NULL, &ce) == ANE_OK ? 0 : 1);
    }
    int status = 0;
    return waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static int check_stale_stage_recovery(void) {
    static const char mil_stale[] =
        "program(1.3) { func main<ios18>(tensor<fp16,[1,2,3,5]> x) {\n"
        " tensor<fp16,[1,2,3,5]> y = relu(x=x)[name=string(\"c_stale\")];\n} -> (y); }";
    static const char mil_foreign[] =
        "program(1.3) { func main<ios18>(tensor<fp16,[1,2,3,7]> x) {\n"
        " tensor<fp16,[1,2,3,7]> y = relu(x=x)[name=string(\"c_foreign\")];\n} -> (y); }";
    ane_program p_stale = {.mil = mil_stale, .bytes = sizeof mil_stale - 1};
    ane_program p_foreign = {.mil = mil_foreign, .bytes = sizeof mil_foreign - 1};
    ane_error e = {0};
    ane_session *s = NULL, *other = NULL;
    char dir[4096] = {0}, lock[4096] = {0}, mil_path[4096] = {0};
    MUST(leak_in_child(&p_stale));
    MUST(leak_in_child(&p_foreign));
    MUST(find_stage_dir("c_foreign", dir, sizeof dir));
    MUST(snprintf(lock, sizeof lock, "%s/.ane-native.lock", dir) < (int)sizeof lock);
    MUST(snprintf(mil_path, sizeof mil_path, "%s/model.mil", dir) < (int)sizeof mil_path);
    MUST(unlink(lock) == 0);
    MUST(ane_open(&p_foreign, &other, NULL, &e) == ANE_STAGE && !other);
    struct stat st;
    MUST(stat(mil_path, &st) == 0);
    MUST(remove_stage_dir(dir));
    dir[0] = 0;
    MUST(ane_open(&p_stale, &s, NULL, &e) == ANE_OK && s != NULL);
    MUST(ane_open(&p_stale, &other, NULL, &e) == ANE_STAGE && !other);
    MUST(close_session(&s, &e) == ANE_OK);
    return 0;
failed:
    if (dir[0])
        MUST(remove_stage_dir(dir));
    ane_close(other, NULL);
    ane_close(s, NULL);
    return 1;
}

int main(void) {
    /* check_stale_stage_recovery forks without exec; keep before ObjC/ANE init. */
    return check_stale_stage_recovery() || check_device() || check_invalid_open() ||
           check_session_lifecycle();
}
