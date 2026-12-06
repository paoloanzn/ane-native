#include <ane/ane.hpp>
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <optional>
#include <dlfcn.h>
#include <sys/sysctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <mach-o/dyld.h>
#include <unistd.h>
#include <cerrno>
#include <filesystem>
#include <string>
#include <sstream>
#include <vector>
#include <thread>
#include <CoreFoundation/CoreFoundation.h>

// Optional, system-wide OS telemetry. No IOKit user client or driver calls.
extern "C" {
#define WEAK_REPORT __attribute__((weak_import))
CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t, uint64_t,
                                            uint64_t) WEAK_REPORT;
CFTypeRef IOReportCreateSubscription(CFAllocatorRef, CFMutableDictionaryRef,
                                     CFMutableDictionaryRef *, uint64_t, CFTypeRef) WEAK_REPORT;
CFDictionaryRef IOReportCreateSamples(CFTypeRef, CFMutableDictionaryRef, CFTypeRef) WEAK_REPORT;
CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef, CFDictionaryRef, CFTypeRef) WEAK_REPORT;
CFStringRef IOReportChannelGetGroup(CFDictionaryRef) WEAK_REPORT;
CFStringRef IOReportChannelGetSubGroup(CFDictionaryRef) WEAK_REPORT;
CFStringRef IOReportChannelGetChannelName(CFDictionaryRef) WEAK_REPORT;
CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef) WEAK_REPORT;
int IOReportChannelGetFormat(CFDictionaryRef) WEAK_REPORT;
int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int32_t) WEAK_REPORT;
#undef WEAK_REPORT
}
namespace {
using clock_t = std::chrono::steady_clock;
double us(clock_t::time_point t) {
    return std::chrono::duration<double, std::micro>(clock_t::now() - t).count();
}
void insist(bool ok, const char *s) {
    if (!ok)
        throw std::runtime_error(s);
}
const char *pair_graph = R"(program(1.3) {
func main<ios18>(tensor<fp16, [1, 16, 3, 65]> zebra, tensor<fp16, [1, 16, 3, 65]> apricot) {
 tensor<fp16, [1, 16, 3, 65]> difference = sub(x=zebra,y=apricot)[name=string("difference")];
 tensor<fp16, [1, 16, 3, 65]> product = mul(x=zebra,y=apricot)[name=string("product")];
} -> (product, difference); })";
void pair_test(bool bench) {
    ane_program p{pair_graph, strlen(pair_graph), nullptr, 0};
    ane_setup_times t{};
    ane::session s(p, &t);
    insist(s.count(ANE_INPUT) == 2 && s.count(ANE_OUTPUT) == 2, "wrong tensor counts");
    for (auto d : {ANE_INPUT, ANE_OUTPUT})
        for (size_t i = 0; i < s.count(d); i++) {
            auto &v = s.info(d, i);
            printf("%s[%zu] %s %zux%zux%zu row=%zu plane=%zu batch=%zu\n",
                   d == ANE_INPUT ? "in" : "out", i, v.name, v.channels, v.height, v.width,
                   v.row_bytes, v.plane_bytes, v.batch_bytes);
        }
    size_t a = strcmp(s.info(ANE_INPUT, 0).name, "zebra") == 0 ? 0 : 1, b = 1 - a;
    insist(!strcmp(s.info(ANE_INPUT, a).name, "zebra") &&
               !strcmp(s.info(ANE_INPUT, b).name, "apricot"),
           "unknown input names");
    size_t m = strcmp(s.info(ANE_OUTPUT, 0).name, "product@output") == 0 ? 0 : 1, d = 1 - m;
    insist(!strcmp(s.info(ANE_OUTPUT, m).name, "product@output") &&
               !strcmp(s.info(ANE_OUTPUT, d).name, "difference@output"),
           "unknown output names");
    size_t n = s.info(ANE_INPUT, 0).elements;
    std::vector<float> x(n), y(n), v(n), w(n);
    std::vector<double> runs, writes, reads;
    int loops = bench ? 111 : 6;
    double first = 0;
    for (int k = 0; k < loops; k++) {
        for (size_t i = 0; i < n; i++) {
            x[i] = float(int((i * 23 + k * 7) % 31) - 15);
            y[i] = float(int((i * 13 + k * 11) % 17) - 8);
        }
        auto ts = clock_t::now();
        s.write(a, x.data(), n);
        s.write(b, y.data(), n);
        double wi = us(ts);
        ts = clock_t::now();
        s.evaluate();
        double ev = us(ts);
        ts = clock_t::now();
        s.read(m, v.data(), n);
        s.read(d, w.data(), n);
        double re = us(ts);
        if (!k)
            first = ev;
        if (k >= 11) {
            runs.push_back(ev);
            writes.push_back(wi);
            reads.push_back(re);
        }
        for (size_t i = 0; i < n; i++)
            insist(v[i] == x[i] * y[i] && w[i] == x[i] - y[i], "multi-I/O reference mismatch");
    }
    if (bench) {
        for (auto z : {&runs, &reads, &writes})
            std::sort(z->begin(), z->end());
        printf("compile %.1f us load %.1f us first eval %.1f us; 100 warm: eval p50 %.1f p95 %.1f "
               "us; write p50 %.1f read p50 %.1f us\n",
               t.compile_ns / 1e3, t.load_ns / 1e3, first, runs[49], runs[94], writes[49],
               reads[49]);
    }
    s.close();
}
// Two signed channel permutations with an observable activation quantizer between them.
void quantized_test(bool bench) {
    auto open = [](bool quantized) {
        const char *fp =
            R"(tensor<fp16,[16,16,1,1]> w = const()[name=string("w"),val=tensor<fp16,[16,16,1,1]>(BLOBFILE(path=string("@model_path/weights/w.bin"),offset=uint64(64)))];)";
        const char *i8 =
            R"(tensor<fp16,[16,16,1,1]> w = constexpr_affine_dequantize()[axis=int32(0),name=string("w"),quantized_data=tensor<int8,[16,16,1,1]>(BLOBFILE(path=string("@model_path/weights/w.bin"),offset=uint64(64))),scale=fp16(0x1p-1),zero_point=int8(0)];)";
        const char *qdq = R"(fp16 sc = const()[name=string("sc"),val=fp16(0x1p-1)];
          string dt = const()[name=string("dt"),val=string("int8")];
          tensor<int8,[1,16,2,65]> q = quantize(input=a,scale=sc,output_dtype=dt)[name=string("q")];
          tensor<fp16,[1,16,2,65]> z = dequantize(input=q,scale=sc)[name=string("z")];)";
        auto conv = [](std::string result, std::string input) {
            return "tensor<fp16,[1,16,2,65]> " + result + " = conv(x=" + input +
                   ",weight=w,strides=st,pad_type=pt,pad=pd,dilations=st,groups=g)[name=string(\"" +
                   result + "\")];";
        };
        std::string mil = R"(program(1.3) { func main<ios18>(tensor<fp16,[1,16,2,65]> x) {
          tensor<int32,[2]> st = const()[name=string("st"),val=tensor<int32,[2]>([1,1])];
          tensor<int32,[4]> pd = const()[name=string("pd"),val=tensor<int32,[4]>([0,0,0,0])];
          string pt = const()[name=string("pt"),val=string("valid")];
          int32 g = const()[name=string("g"),val=int32(1)];)";
        mil += (quantized ? i8 : fp) + conv("a", "x");
        if (quantized)
            mil += qdq;
        mil += conv("y", quantized ? "z" : "a") + "} -> (y); }";
        size_t stride = quantized ? 1 : 2;
        std::vector<uint8_t> blob(128 + 256 * stride);
        auto store = [&](size_t pos, auto value) {
            memcpy(blob.data() + pos, &value, sizeof value);
        };
        store(0, uint32_t(1));
        store(4, uint32_t(2));
        store(64, uint32_t(0xdeadbeef));
        store(68, uint32_t(quantized ? 4 : 1));
        store(72, uint64_t(256 * stride));
        store(80, uint64_t(128));
        for (size_t c = 0; c < 16; ++c) {
            auto offset = 128 + stride * (16 * c + (c + 3) % 16);
            int sign = c % 3 ? 1 : -1;
            if (quantized)
                store(offset, int8_t(2 * sign));
            else
                store(offset, static_cast<_Float16>(sign));
        }
        ane_weight weight{"w.bin", blob.data(), blob.size()};
        return ane::session(ane_program{mil.data(), mil.size(), &weight, 1});
    };
    auto fp = open(false), i8 = open(true);
    constexpr size_t plane = 2 * 65, cells = 16 * plane;
    std::vector<float> x(cells), a(cells), b(cells);
    size_t saturated = 0, rounded = 0, ties = 0, ties_even = 0, ties_away = 0, ties_up = 0;
    std::vector<double> runs[2];
    for (int step = 0; step < (bench ? 55 : 4); ++step) {
        for (size_t i = 0; i < cells; ++i)
            x[i] = float(int((i * 37 + step * 59) % 1291) - 645) / 8;
        auto run = [&](ane::session &s, std::vector<float> &out, int which) {
            s.write(0, x.data(), cells);
            auto t = clock_t::now();
            s.evaluate();
            auto elapsed = us(t);
            s.read(0, out.data(), cells);
            if (step >= 5)
                runs[which].push_back(elapsed);
        };
        if (step % 2) {
            run(fp, a, 0);
            run(i8, b, 1);
        } else {
            run(i8, b, 1);
            run(fp, a, 0);
        }
        for (size_t c = 0; c < 16; ++c)
            for (size_t p = 0; p < plane; ++p) {
                auto inner = (c + 3) % 16;
                float sign = c % 3 ? 1.f : -1.f;
                float v = (inner % 3 ? 1.f : -1.f) * x[((inner + 3) % 16) * plane + p];
                float code =
                    std::round(2 * v); // M4 regression baseline: halfway values away from zero.
                float expected = sign * 0.5f * std::clamp(code, -128.f, 127.f);
                insist(a[c * plane + p] == sign * v, "FP16 two-layer reference mismatch");
                if (std::fabs(2 * v - code) == 0.5f && 2 * v >= -128.f && 2 * v <= 127.f) {
                    float obs = b[c * plane + p] * sign * 2;
                    ++ties;
                    ties_even += (obs == std::nearbyint(2 * v));
                    ties_away += (obs == code);
                    ties_up += (obs == std::ceil(2 * v));
                }
                if (b[c * plane + p] != expected)
                    throw std::runtime_error(
                        "quantized convolution mismatch: pre-Q=" + std::to_string(v) +
                        " expected=" + std::to_string(expected) +
                        " actual=" + std::to_string(b[c * plane + p]));
                if (code < -128 || code > 127)
                    ++saturated;
                else if (expected != sign * v)
                    ++rounded;
            }
    }
    printf("interior ties %zu; agree with even %zu, away %zu, up %zu\n", ties, ties_even, ties_away,
           ties_up);
    insist(saturated && rounded, "quantizer had no observable effect");
    printf("two-layer convolution FP16 and W8A8 matched: %zu saturated, %zu rounded without "
           "saturation\n",
           saturated, rounded);
    if (bench) {
        for (auto &r : runs)
            std::sort(r.begin(), r.end());
        printf("warm eval p50 / p95 us: FP16 %.1f / %.1f, W8A8 %.1f / %.1f\n", runs[0][24],
               runs[0][47], runs[1][24], runs[1][47]);
    }
}
void benchmark_link_handoff(size_t width) {
    auto shape = [](size_t w) { return "tensor<fp16,[1,16,2," + std::to_string(w) + "]>"; };
    auto t = shape(width);
    auto mil =
        "program(1.3) { func main<ios18>(" + t + " sample) { " + t +
        " clipped = relu(x=sample)[name=string(\"clip\")]; } -> (clipped); func square<ios18>(" +
        t + " operand) { " + t +
        " squared = mul(x=operand,y=operand)[name=string(\"square\")]; } -> (squared); }";
    ane::session s(ane_program{mil.data(), mil.size(), nullptr, 0});
    const auto clip = s.procedure_index("main"), square = s.procedure_index("square");
    const size_t n = 16 * 2 * width;
    insist(s.info(ANE_OUTPUT, 0).elements == n, "unexpected procedure output size");
    std::vector<float> x(n), y(n), squared(n);
    std::vector<uint16_t> hop(n);
    std::vector<double> roundtrip, linked;
    for (int k = 0; k < 110; ++k) {
        for (size_t i = 0; i < n; ++i) {
            x[i] = float(int((i * 17 + k * 11) % 25) - 12);
            const float positive = std::max(0.f, x[i]);
            squared[i] = positive * positive;
        }
        s.select_procedure(clip);
        s.write(0, x.data(), n);
        // Paired measurements: same producer output, alternating which path runs first.
        for (int pass = 0; pass < 2; ++pass) {
            bool direct = (k + pass) % 2;
            s.select_procedure(clip);
            s.evaluate(); // fresh producer completion immediately before either handoff
            auto begin = clock_t::now();
            if (!direct)
                s.read_f16(0, hop.data(), n);
            s.select_procedure(square);
            if (direct)
                s.evaluate({s.output_to(clip, 0, 0)});
            else {
                s.write_f16(0, hop.data(), n);
                s.evaluate();
            }
            double t = us(begin);
            if (k >= 10)
                (direct ? linked : roundtrip).push_back(t);
            s.read(0, y.data(), n);
            insist(y == squared, "forwarded square mismatch");
        }
    }
    std::sort(roundtrip.begin(), roundtrip.end());
    std::sort(linked.begin(), linked.end());
    printf("width %zu dense %zu bytes: consumer including handoff (100 paired samples, us) "
           "host staged p50 %.1f p95 %.1f; linked p50 %.1f p95 %.1f\n",
           width, n * sizeof(uint16_t), roundtrip[49], roundtrip[94], linked[49], linked[94]);
}
// Gradient of 1/2 ||XW - T||^2. The repeated Hadamard design gives X^t X = 32I,
// so both the loss and every weight after each SGD step have closed-form oracles.
void linear_training_test() {
    constexpr size_t m = 32, k = 16, n = 32;
    const char *mil =
        R"(program(1.3) { func main<ios18>(tensor<fp16,[1,1,32,32]> prediction, tensor<fp16,[1,1,32,32]> target) {
        tensor<fp16,[1,1,32,32]> residual = sub(x=prediction,y=target)[name=string("residual")]; } -> (residual); })";
    ane::session fwd(ane_matmul{m, n, k, 0, 0}), dw(ane_matmul{k, n, m, 1, 0}),
        dx(ane_matmul{m, k, n, 0, 1});
    ane::session err(ane_program{mil, strlen(mil), nullptr, 0});
    std::vector<float> x(m * k), w(k * n, 0), target(m * n), g(k * n), gx(m * k), r(m * n);
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < k; ++j)
            x[i * k + j] = __builtin_parity(static_cast<unsigned>(i & j)) ? -1 : 1;
    auto owner = [](size_t j) { return (5 * j + 3) % k; };
    auto sign = [](size_t j) { return (j % 3 == 1) ? -1.f : 1.f; };
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < n; ++j)
            target[i * n + j] = sign(j) * x[i * k + owner(j)];
    fwd.write(fwd.tensor_index(ANE_INPUT, "lhs"), x.data(), x.size());
    dw.write(dw.tensor_index(ANE_INPUT, "lhs"), x.data(), x.size());
    err.write(err.tensor_index(ANE_INPUT, "target"), target.data(), target.size());
    for (int step = 0; step <= 4; ++step) {
        fwd.write(fwd.tensor_index(ANE_INPUT, "rhs"), w.data(), w.size());
        fwd.evaluate();
        err.evaluate({fwd.output_to(0, 0, err.tensor_index(ANE_INPUT, "prediction"))});
        dw.evaluate({err.output_to(0, 0, dw.tensor_index(ANE_INPUT, "rhs"))});
        dx.write(dx.tensor_index(ANE_INPUT, "rhs"), w.data(), w.size());
        dx.evaluate({err.output_to(0, 0, dx.tensor_index(ANE_INPUT, "lhs"))});
        dw.read(0, g.data(), g.size());
        dx.read(0, gx.data(), gx.size());
        err.read(0, r.data(), r.size());
        const float gap = std::ldexp(1.f, -step);
        double loss = 0;
        for (size_t i = 0; i < r.size(); ++i) {
            insist(r[i] == -gap * target[i], "linear residual mismatch");
            loss += 0.5 * r[i] * r[i];
        }
        insist(loss == 0.5 * m * n * gap * gap, "training loss mismatch");
        for (size_t i = 0; i < m; ++i)
            for (size_t p = 0; p < k; ++p)
                insist(gx[i * k + p] == -2 * gap * (1 - gap) * x[i * k + p],
                       "linear input gradient mismatch");
        for (size_t p = 0; p < k; ++p)
            for (size_t j = 0; j < n; ++j) {
                auto teacher = p == owner(j) ? sign(j) : 0.f;
                insist(g[p * n + j] == -float(m) * gap * teacher &&
                           w[p * n + j] == (1 - gap) * teacher,
                       "linear parameter or gradient mismatch");
                if (step < 4)
                    w[p * n + j] -= g[p * n + j] / (2 * m);
            }
        printf("linear SGD step %d loss %.3f (residual, dX, dW and parameters exact)\n", step,
               loss);
    }
}
template <class T> struct cf_ref {
    T value{};
    explicit cf_ref(T v = nullptr) : value(v) {}
    ~cf_ref() {
        if (value)
            CFRelease(value);
    }
    cf_ref(const cf_ref &) = delete;
    cf_ref &operator=(const cf_ref &) = delete;
};
// No compiler invocation: ask the installed compiler how it renders a typed dictionary.
void compiler_options_test() {
    void *lib = dlopen("/System/Library/PrivateFrameworks/ANECompiler.framework/ANECompiler",
                       RTLD_LOCAL | RTLD_NOW);
    insist(lib, "cannot load ANECompiler");
    struct close_handle {
        void *p;
        ~close_handle() { dlclose(p); }
    } handle{lib};
    using formatter = CFStringRef (*)(CFDictionaryRef);
    auto format = reinterpret_cast<formatter>(dlsym(lib, "ANECCreateCompilerOptionsCFString"));
    insist(format, "compiler option formatter unavailable");
    auto render = [&](const char *label, CFStringRef key = nullptr, CFTypeRef value = nullptr) {
        cf_ref dict(CFDictionaryCreateMutable(nullptr, 1, &kCFTypeDictionaryKeyCallBacks,
                                              &kCFTypeDictionaryValueCallBacks));
        insist(dict.value, "cannot create option dictionary");
        if (key)
            CFDictionarySetValue(dict.value, key, value);
        cf_ref text(format(dict.value));
        char buffer[4096];
        insist(text.value && CFGetTypeID(text.value) == CFStringGetTypeID() &&
                   CFStringGetCString(text.value, buffer, sizeof buffer, kCFStringEncodingUTF8),
               "unexpected compiler option response");
        printf("%-20s %s\n", label, buffer);
        std::istringstream words(buffer);
        std::vector<std::string> tokens;
        for (std::string word; words >> word;)
            tokens.push_back(word);
        return tokens;
    };
    auto base = render("empty");
    auto check_added = [&](auto tokens, const std::vector<std::string> &added) {
        auto pos = std::search(tokens.begin(), tokens.end(), added.begin(), added.end());
        insist(pos != tokens.end(), "compiler did not serialize requested option");
        tokens.erase(pos, pos + added.size());
        insist(tokens == base, "unexpected additional compiler option difference");
    };
    check_added(render("L2EnableResident", CFSTR("L2CacheMode"), CFSTR("L2EnableResident")),
                {"--fl2-cache-mode", "resident"});
    check_added(render("L2DisableResident", CFSTR("L2CacheMode"), CFSTR("L2DisableResident")),
                {"--fl2-cache-mode", "nonresident"});
    auto analytics = CFSTR("GenerateStaticPerfAnalytics");
    insist(render("analytics false", analytics, kCFBooleanFalse) == base,
           "false analytics differs from default");
    check_added(render("analytics true", analytics, kCFBooleanTrue),
                {"--generate-static-perf-analytics"});
}
struct scalar_channel {
    CFStringRef group, subgroup, name, unit;
};
CFDictionaryRef find_channel(CFDictionaryRef dict, const scalar_channel &key) {
    insist(dict && CFGetTypeID(dict) == CFDictionaryGetTypeID(), "no IOReport dictionary");
    auto channels = static_cast<CFArrayRef>(CFDictionaryGetValue(dict, CFSTR("IOReportChannels")));
    insist(channels && CFGetTypeID(channels) == CFArrayGetTypeID(), "no IOReport channels");
    CFDictionaryRef match = nullptr;
    auto eq = [](CFTypeRef v, CFStringRef s) {
        return v && CFGetTypeID(v) == CFStringGetTypeID() && CFEqual(v, s);
    };
    for (CFIndex i = 0; i < CFArrayGetCount(channels); ++i) {
        auto d = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(channels, i));
        if (!d || CFGetTypeID(d) != CFDictionaryGetTypeID())
            continue;
        if (eq(IOReportChannelGetGroup(d), key.group) &&
            (!key.subgroup || eq(IOReportChannelGetSubGroup(d), key.subgroup)) &&
            eq(IOReportChannelGetChannelName(d), key.name)) {
            insist(!match && IOReportChannelGetFormat(d) == 1 &&
                       eq(IOReportChannelGetUnitLabel(d), key.unit),
                   "ambiguous ANE channel or unsupported format/units");
            match = d;
        }
    }
    insist(match, "requested ANE scalar channel unavailable");
    return match;
}
// Subscribe only to named scalar channels in a single advertised group. Never assume
// the order in the subscription or the sample matches our requested order.
struct scalar_subscription {
    cf_ref<CFMutableDictionaryRef> subscribed;
    cf_ref<CFTypeRef> sub;
    template <size_t N> explicit scalar_subscription(const scalar_channel (&keys)[N]) {
        insist(IOReportCopyChannelsInGroup && IOReportCreateSubscription && IOReportCreateSamples &&
                   IOReportCreateSamplesDelta && IOReportChannelGetGroup &&
                   (!keys[0].subgroup || IOReportChannelGetSubGroup) &&
                   IOReportChannelGetChannelName && IOReportChannelGetUnitLabel &&
                   IOReportChannelGetFormat && IOReportSimpleGetIntegerValue,
               "optional IOReport interface unavailable");
        cf_ref group(IOReportCopyChannelsInGroup(keys[0].group, keys[0].subgroup, 0, 0, 0));
        const void *items[N];
        for (size_t i = 0; i < N; ++i)
            items[i] = find_channel(group.value, keys[i]);
        cf_ref only(CFArrayCreate(nullptr, items, N, &kCFTypeArrayCallBacks));
        cf_ref filter(CFDictionaryCreateMutableCopy(nullptr, 0, group.value));
        insist(only.value && filter.value, "cannot allocate channel filter");
        CFDictionarySetValue(filter.value, CFSTR("IOReportChannels"), only.value);
        sub.value =
            IOReportCreateSubscription(nullptr, filter.value, &subscribed.value, 0, nullptr);
        insist(sub.value && subscribed.value, "ANE scalar subscription unavailable");
        for (auto &key : keys)
            find_channel(subscribed.value, key);
    }
    auto sample() const {
        auto v = IOReportCreateSamples(sub.value, subscribed.value, nullptr);
        insist(v, "cannot sample ANE counters");
        return cf_ref(v);
    }
};
int64_t scalar_delta(CFDictionaryRef delta, const scalar_channel &key) {
    auto value = IOReportSimpleGetIntegerValue(find_channel(delta, key), 0);
    insist(value >= 0, "invalid ANE scalar delta");
    return value;
}
// Sweep channel counts at a fixed spatial size; keep I/O casts and the evaluation count constant.
// A basis input checks weight layout; the timed dense input uses all weights.
void weight_sweep(bool traffic, bool control_only = false) {
    const scalar_channel rd[] = {
        {CFSTR("AMC Stats"), CFSTR("Perf Counters"), CFSTR("ANE DCS RD"), CFSTR("B")}};
    std::optional<scalar_subscription> counts;
    if (traffic)
        counts.emplace(rd);
    for (int c : {256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 8192}) {
        int sp = c == 8192 ? 32 : 64;
        auto shape = "[1," + std::to_string(c) + ",1," + std::to_string(sp) + "]";
        auto fp = "tensor<fp32," + shape + ">", hp = "tensor<fp16," + shape + ">";
        auto wt = "tensor<fp16,[" + std::to_string(c) + "," + std::to_string(c) + ",1,1]>";
        std::string mil =
            "program(1.3) { func main<ios18>(" + fp + " x) { " + R"(
            string half = const()[name=string("half"),val=string("fp16")];
            string full = const()[name=string("full"),val=string("fp32")];
            tensor<int32,[2]> st = const()[name=string("st"),val=tensor<int32,[2]>([1,1])];
            tensor<int32,[4]> pd = const()[name=string("pd"),val=tensor<int32,[4]>([0,0,0,0])];
            string pt = const()[name=string("pt"),val=string("valid")];
            int32 g = const()[name=string("g"),val=int32(1)];)" +
            hp + " h = cast(x=x,dtype=half)[name=string(\"h\")]; " + wt +
            " w = const()[name=string(\"w\"),val=" + wt +
            "(BLOBFILE(path=string(\"@model_path/weights/w.bin\"),offset=uint64(64)))]; " + hp +
            " a = "
            "conv(x=h,weight=w,strides=st,pad_type=pt,pad=pd,dilations=st,groups=g)[name=string("
            "\"a\")]; " +
            fp + " y = cast(x=a,dtype=full)[name=string(\"y\")]; } -> (y); }";
        const size_t bytes = 2 * size_t(c) * c;
        std::vector<uint8_t> blob(128 + bytes);
        auto store = [&](size_t off, auto v) { memcpy(blob.data() + off, &v, sizeof v); };
        store(0, uint32_t(1));
        store(4, uint32_t(2));
        store(64, uint32_t(0xdeadbeef));
        store(68, uint32_t(1));
        store(72, uint64_t(bytes));
        store(80, uint64_t(128));
        auto mantissa = [c](int o, int i) {
            uint32_t h = uint32_t(o * c + i + 1);
            h = (h ^ (h >> 16)) * 0x85ebca6bu;
            h = (h ^ (h >> 13)) * 0xc2b2ae35u;
            return int((h ^ (h >> 16)) & 1023);
        };
        std::vector<float> sum(c), rounded_sum(c);
        for (int o = 0; o < c; ++o) {
            int units = 0, rounded = 0;
            for (int i = 0; i < c; ++i) {
                int m = mantissa(o, i);
                store(128 + 2 * size_t(o * c + i), uint16_t(0x2000 | m));
                units += 1024 + m;
                rounded += 1024 + ((m + 1) & ~1);
            }
            rounded_sum[o] = float(static_cast<_Float16>(std::ldexp(float(rounded), -17)));
            sum[o] = float(static_cast<_Float16>(std::ldexp(float(units), -17)));
        }
        ane_weight w{"w.bin", blob.data(), blob.size()};
        ane::session s(ane_program{mil.data(), mil.size(), &w, 1});
        for (auto dir : {ANE_INPUT, ANE_OUTPUT}) {
            const auto &v = s.info(dir, 0);
            insist(v.dtype == ANE_FP32 && v.channels == size_t(c) && v.height == 1 &&
                       v.width == size_t(sp),
                   "weight sweep shape or dtype mismatch");
        }
        std::vector<float> x(size_t(c) * sp), y(x.size());
        auto basis = [c](int j) { return (c - 1 - 113 * j % c); };
        for (int j = 0; j < sp; ++j)
            x[basis(j) * sp + j] = 1;
        s.write(0, x.data(), x.size());
        s.evaluate();
        s.read(0, y.data(), y.size());
        size_t basis_exact = 0;
        for (int o = 0; o < c; ++o)
            for (int j = 0; j < sp; ++j) {
                int m = mantissa(o, basis(j));
                float units = y[o * sp + j] * 131072;
                insist(units == 1024 + ((m + 1) & ~1), "constant conv basis rounding changed");
                basis_exact += units == 1024 + m;
            }
        printf("C=%d conv basis: %zu/%zu supplied weights exact, %zu one ULP higher\n", c,
               basis_exact, y.size(), y.size() - basis_exact);
        if (control_only) {
            // Identical positive values through a non-product graph, including host conversions.
            std::vector<float> selected(y.size()), copied(y.size());
            for (int o = 0; o < c; ++o)
                for (int j = 0; j < sp; ++j)
                    selected[o * sp + j] = std::ldexp(float(1024 + mantissa(o, basis(j))), -17);
            auto relu = "program(1.3) { func main<ios18>(" + hp + " x) { " + hp +
                        " y = relu(x=x)[name=string(\"positive_control\")]; } -> (y); }";
            ane::session copy(ane_program{relu.data(), relu.size(), nullptr, 0});
            copy.write(0, selected.data(), selected.size());
            copy.evaluate();
            copy.read(0, copied.data(), copied.size());
            insist(copied == selected, "positive ReLU did not preserve supplied values");
            printf("ReLU: %zu/%zu supplied weights exact\n", copied.size(), copied.size());
            // W * B and B^T * W^T select the same entries using opposite dynamic operand roles.
            for (bool right : {false, true}) {
                ane::session mat(
                    ane_matmul{size_t(right ? sp : c), size_t(right ? c : sp), size_t(c), 0, 0});
                std::vector<float> weights(size_t(c) * c), selectors(size_t(c) * sp);
                for (int o = 0; o < c; ++o)
                    for (int i = 0; i < c; ++i)
                        weights[right ? i * c + o : o * c + i] =
                            std::ldexp(float(1024 + mantissa(o, i)), -17);
                for (int j = 0; j < sp; ++j)
                    selectors[right ? j * c + basis(j) : basis(j) * sp + j] = 1;
                mat.write(mat.tensor_index(ANE_INPUT, right ? "rhs" : "lhs"), weights.data(), weights.size());
                mat.write(mat.tensor_index(ANE_INPUT, right ? "lhs" : "rhs"), selectors.data(),
                          selectors.size());
                mat.evaluate();
                std::vector<float> out(y.size());
                mat.read(0, out.data(), out.size());
                size_t exact = 0;
                for (int o = 0; o < c; ++o)
                    for (int j = 0; j < sp; ++j) {
                        float v = out[right ? j * c + o : o * sp + j];
                        insist(v == y[o * sp + j], "dynamic operand differs from constant conv");
                        exact += v == selected[o * sp + j];
                    }
                printf("dynamic %s: %zu/%zu exact, all match conv\n", right ? "rhs" : "lhs", exact,
                       out.size());
            }
            return;
        }
        for (size_t k = 0; k < x.size(); ++k)
            x[k] = k % 2 ? -1.f : 1.f;
        s.write(0, x.data(), x.size());
        for (int warm = 0; warm < 5; ++warm)
            s.evaluate();
        constexpr int calls = 30;
        auto measured = [&](bool active, double idle_us) {
            auto before = counts ? counts->sample() : cf_ref<CFDictionaryRef>{};
            auto start = clock_t::now();
            if (active) {
                for (int i = 0; i < calls; ++i)
                    s.evaluate();
            } else
                std::this_thread::sleep_for(std::chrono::duration<double, std::micro>(idle_us));
            double elapsed = us(start);
            int64_t bytes_read = 0;
            if (counts) {
                auto after = counts->sample();
                cf_ref delta(IOReportCreateSamplesDelta(before.value, after.value, nullptr));
                bytes_read = scalar_delta(delta.value, rd[0]);
            }
            return std::make_pair(elapsed, bytes_read);
        };
        auto active = measured(true, 0);
        s.read(0, y.data(), y.size());
        int original = 0, adjusted = 0;
        double max_rel = 0;
        for (int o = 0; o < c; ++o)
            for (int j = 0; j < sp; ++j) {
                float v = j % 2 ? -y[o * sp + j] : y[o * sp + j];
                int exponent;
                std::frexp(sum[o], &exponent);
                insist(std::isfinite(v) && std::abs(v - sum[o]) <= std::ldexp(1.f, exponent - 11),
                       "dense convolution exceeded one FP16 ULP of the reference");
                original += v == sum[o];
                adjusted += v == rounded_sum[o];
                max_rel = std::max(max_rel, double(std::abs(v - sum[o]) / sum[o]));
            }
        printf("%d x %d: %.3f MiB weights, %.3f ms/eval, dense supplied/adjusted %d/%d of %zu (max "
               "rel %.7f)",
               c, sp, double(bytes) / 1048576, active.first / (1000 * calls), original, adjusted,
               y.size(), max_rel);
        if (traffic) {
            auto idle = measured(false, active.first);
            printf("; system DCS reads active/idle %lld/%lld B in %.2f/%.2f ms",
                   (long long)active.second, (long long)idle.second, active.first / 1000,
                   idle.first / 1000);
        }
        puts("");
    }
}
// The ANE energy channel is named "ANE" on the verified configuration and "ANE0" on Apple
// M2 Max; probe the Energy Model group so the measurement runs on either naming. Returns a
// retained channel name, or nullptr when this host advertises neither.
CFStringRef find_energy_channel() {
    if (!IOReportCopyChannelsInGroup)
        return nullptr;
    cf_ref group(IOReportCopyChannelsInGroup(CFSTR("Energy Model"), nullptr, 0, 0, 0));
    insist(group.value && CFGetTypeID(group.value) == CFDictionaryGetTypeID(),
           "no Energy Model group");
    auto channels =
        static_cast<CFArrayRef>(CFDictionaryGetValue(group.value, CFSTR("IOReportChannels")));
    insist(channels && CFGetTypeID(channels) == CFArrayGetTypeID(), "no IOReport channels");
    auto eq = [](CFTypeRef v, CFStringRef s) {
        return v && CFGetTypeID(v) == CFStringGetTypeID() && CFEqual(v, s);
    };
    const char *candidates[] = {"ANE", "ANE0"};
    for (const char *name : candidates) {
        cf_ref key(CFStringCreateWithCString(kCFAllocatorDefault, name, kCFStringEncodingUTF8));
        insist(key.value, "cannot create candidate channel name");
        CFIndex matches = 0;
        for (CFIndex i = 0; i < CFArrayGetCount(channels); ++i) {
            auto d = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(channels, i));
            if (!d || CFGetTypeID(d) != CFDictionaryGetTypeID())
                continue;
            if (eq(IOReportChannelGetGroup(d), CFSTR("Energy Model")) &&
                eq(IOReportChannelGetChannelName(d), key.value) &&
                IOReportChannelGetFormat(d) == 1 &&
                eq(IOReportChannelGetUnitLabel(d), CFSTR("mJ")))
                ++matches;
        }
        if (matches == 1)
            return static_cast<CFStringRef>(CFRetain(key.value));
    }
    return nullptr;
}
void energy_test() {
    cf_ref channel(find_energy_channel());
    if (!channel.value) {
        printf("skipped: no ANE energy channel (mJ) in Energy Model on this host\n");
        return;
    }
    const scalar_channel energy[] = {
        {CFSTR("Energy Model"), nullptr, channel.value, CFSTR("mJ")}};
    scalar_subscription counters(energy);
    constexpr int n = 256;
    ane::session s(ane_matmul{n, n, n, 0, 0});
    const auto left = s.tensor_index(ANE_INPUT, "lhs"), right = s.tensor_index(ANE_INPUT, "rhs");
    std::vector<float> x(n * n), w(n * n), ref(n * n), y(n * n);
    auto gemm = [&](float *dst) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1, x.data(), n, w.data(), n,
                    0, dst, n);
    };
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = float(int((i * 11 + i / 17) % 5) - 2);
    s.write(right, w.data(), w.size());
    const char *names[] = {"idle", "accelerate", "framework"};
    for (int trial = 0; trial < 3; ++trial) {
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = float(int((i * 17 + i / 19 + trial) % 7) - 3);
        s.write(left, x.data(), x.size());
        gemm(ref.data());
        // Settle after setup; keep the model loaded through all three conditions.
        for (int j = 0; j < 3; ++j) {
            int mode = (trial + j) % 3;
            std::fill(y.begin(), y.end(), -65504.f);
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            auto a = counters.sample();
            auto t = clock_t::now(), end = t + std::chrono::milliseconds(500);
            size_t calls = 0;
            if (!mode)
                std::this_thread::sleep_until(end);
            else
                do {
                    if (mode == 1)
                        gemm(y.data());
                    else
                        s.evaluate();
                    ++calls;
                } while (clock_t::now() < end);
            auto b = counters.sample();
            double ms = us(t) / 1000;
            cf_ref delta(IOReportCreateSamplesDelta(a.value, b.value, nullptr));
            auto mj = scalar_delta(delta.value, energy[0]);
            if (mode == 2)
                s.read(0, y.data(), y.size());
            if (mode)
                insist(y == ref, "energy trial matrix result mismatch");
            printf("trial %d %-10s %zu calls %.1f ms %lld mJ %.3f W (system ANE channel)\n",
                   trial + 1, names[mode], calls, ms, (long long)mj, mj / ms);
        }
    }
}
// Observe an already-loaded request in another process. Only the start/end markers cross
// this socket: no MIL, task data or numerical results are supplied by the observer.
void spill_traffic() {
    const auto g = CFSTR("AMC Stats"), sg = CFSTR("Perf Counters"), u = CFSTR("B");
    const scalar_channel keys[] = {{g, sg, CFSTR("ANE NRT AF RD"), u},
                                   {g, sg, CFSTR("ANE NRT AF WR"), u},
                                   {g, sg, CFSTR("ANE DCS RD"), u},
                                   {g, sg, CFSTR("ANE DCS WR"), u}};
    scalar_subscription counters(keys);
    char exe[4096];
    uint32_t len = sizeof exe;
    insist(!_NSGetExecutablePath(exe, &len), "cannot locate spill worker");
    auto peer = std::filesystem::canonical(exe).parent_path() / "ane_compiler_plans";
    int fd[2];
    insist(!socketpair(AF_UNIX, SOCK_STREAM, 0, fd), "cannot create meter socket");
    fflush(nullptr);
    auto pid = fork();
    if (!pid) {
        close(fd[0]);
        if (dup2(fd[1], 3) < 0)
            _exit(127);
        if (fd[1] != 3)
            close(fd[1]);
        execl(peer.c_str(), peer.c_str(), "--meter-spill", nullptr);
        _exit(127);
    }
    close(fd[1]);
    if (pid < 0) {
        close(fd[0]);
        throw std::runtime_error("cannot start spill worker");
    }
    auto reap = [&] {
        close(fd[0]);
        int status = 0;
        pid_t r;
        do {
            r = waitpid(pid, &status, 0);
        } while (r < 0 && errno == EINTR);
        return r == pid && WIFEXITED(status) && !WEXITSTATUS(status);
    };
    try {
        int yes = 1;
        insist(!setsockopt(fd[0], SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof yes),
               "meter socket setup failed");
        auto get = [&] {
            char c;
            insist(recv(fd[0], &c, 1, 0) == 1, "spill worker disconnected");
            return c;
        };
        auto ack = [&] {
            insist(send(fd[0], "+", 1, 0) == 1, "spill worker lost acknowledgement");
        };
        for (unsigned rows : {256u, 32u})
            for (unsigned trial = 0; trial < 6; ++trial)
                for (unsigned step = 0; step < 3; ++step) {
                    char mode = get();
                    insist(mode == "IWT"[(trial + step) % 3], "unexpected spill window");
                    auto a = counters.sample();
                    ack();
                    insist(get() == 'E', "missing end of spill window");
                    auto b = counters.sample();
                    ack();
                    cf_ref delta(IOReportCreateSamplesDelta(a.value, b.value, nullptr));
                    printf("traffic rows=%u trial=%u mode=%c AF RD/WR, DCS RD/WR (B):", rows,
                           trial + 1, mode);
                    for (const auto &key : keys)
                        printf(" %lld", (long long)scalar_delta(delta.value, key));
                    puts("");
                    fflush(stdout);
                }
    } catch (...) {
        reap();
        throw;
    }
    insist(reap(), "spill worker failed numerical check or close");
}
// Same external inputs and result, different graph boundary. A linked intermediate
// is never mapped on the host. Counters are optional; CTest checks only the math.
void graph_boundary_test(bool measure) {
    const auto group = CFSTR("AMC Stats"), subgroup = CFSTR("Perf Counters"), unit = CFSTR("B");
    const scalar_channel bytes[] = {{group, subgroup, CFSTR("ANE NRT AF RD"), unit},
                                    {group, subgroup, CFSTR("ANE NRT AF WR"), unit},
                                    {group, subgroup, CFSTR("ANE DCS RD"), unit},
                                    {group, subgroup, CFSTR("ANE DCS WR"), unit}};
    std::optional<scalar_subscription> counters;
    if (measure)
        counters.emplace(bytes);
    // Last two have equal element counts, row widths and surface extents but different axes.
    const std::pair<int, int> shapes[] = {{16, 8}, {16, 64}, {16, 256}, {256, 16}};
    for (auto [channels, height] : shapes) {
        auto t =
            "tensor<fp16,[1," + std::to_string(channels) + "," + std::to_string(height) + ",256]>";
        auto graph = [&](bool clip, bool square, bool expose = false) {
            auto mil = "program(1.3) { func main<ios18>(" + t + " x) { ";
            if (clip)
                mil += t + " a = relu(x=x)[name=string(\"clip\")]; ";
            if (square) {
                std::string arg = clip ? "a" : "x";
                mil += t + " y = mul(x=" + arg + ",y=" + arg + ")[name=string(\"square\")]; ";
            }
            mil += expose ? "} -> (a,y); }" : square ? "} -> (y); }" : "} -> (a); }";
            return ane::session(ane_program{mil.data(), mil.size(), nullptr, 0});
        };
        auto one = graph(true, true), first = graph(true, false), second = graph(false, true);
        auto exposed = graph(true, true, true);
        auto link = first.output_to(0, 0, 0);
        insist(exposed.count(ANE_OUTPUT) == 2, "expected two exposed outputs");
        size_t mid = !strcmp(exposed.info(ANE_OUTPUT, 0).name, "a@output") ? 0 : 1;
        insist(!strcmp(exposed.info(ANE_OUTPUT, mid).name, "a@output") &&
                   !strcmp(exposed.info(ANE_OUTPUT, 1 - mid).name, "y@output"),
               "unexpected exposed output names");
        size_t n = channels * height * 256;
        for (auto *s : {&one, &first, &second, &exposed})
            for (auto dir : {ANE_INPUT, ANE_OUTPUT})
                for (size_t i = 0; i < s->count(dir); ++i) {
                    const auto &v = s->info(dir, i);
                    insist(v.elements == n && v.row_bytes == 512 && v.batch_bytes == 2 * n,
                           "graph boundary surface extents changed");
                }
        printf("shape [1,%d,%d,256]\n", channels, height);
        std::vector<float> x(n), ref(n), y(n);
        const char *label[] = {"idle", "one", "linked", "exposed"};
        for (int trial = 0; trial < 4; ++trial) {
            for (size_t i = 0; i < n; ++i) {
                x[i] = float(int((i * 37 + i / 31 + trial * 17) % 67) - 33);
                float a = std::max(x[i], 0.f);
                ref[i] = a * a;
            }
            one.write(0, x.data(), n);
            first.write(0, x.data(), n);
            exposed.write(0, x.data(), n);
            auto run = [&](int mode) {
                if (mode == 1)
                    one.evaluate();
                else if (mode == 2) {
                    first.evaluate();
                    second.evaluate({link});
                } else
                    exposed.evaluate();
            };
            for (int step = 0; step < 4; ++step) {
                int mode = (trial + step) % 4;
                if (mode)
                    run(mode); // warm up both dispatch and surface mapping outside sample
                if (measure) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(150));
                    auto a = counters->sample();
                    auto start = clock_t::now();
                    constexpr int repetitions = 256;
                    if (mode) {
                        for (int rep = 0; rep < repetitions; ++rep)
                            run(mode);
                    } else {
                        std::this_thread::sleep_for(std::chrono::milliseconds(120));
                    }
                    auto b = counters->sample();
                    double ms = us(start) / 1000;
                    cf_ref delta(IOReportCreateSamplesDelta(a.value, b.value, nullptr));
                    printf("%zu B trial %d %-6s %d results %.1f ms; AF RD/WR, DCS RD/WR (B):",
                           n * 2, trial + 1, label[mode], mode ? repetitions : 0, ms);
                    for (auto &key : bytes)
                        printf(" %lld", (long long)scalar_delta(delta.value, key));
                    puts("");
                }
                if (mode) {
                    if (mode == 3) {
                        exposed.read(mid, y.data(), n);
                        for (size_t i = 0; i < n; ++i)
                            insist(y[i] == std::max(x[i], 0.f), "exposed intermediate mismatch");
                        exposed.read(1 - mid, y.data(), n);
                    } else {
                        (mode == 1 ? one : second).read(0, y.data(), n);
                    }
                    insist(y == ref, "graph boundary result mismatch");
                }
            }
        }
        printf(
            "%zu intermediate bytes: private, exposed and linked results matched on four fills\n",
            n * 2);
    }
}
void matrix_benchmark(int dim) {
    auto n = static_cast<size_t>(dim);
    ane_setup_times setup{};
    ane::session s(ane_matmul{n, n, n, 0, 0}, &setup);
    auto lhs = s.tensor_index(ANE_INPUT, "lhs"), rhs = s.tensor_index(ANE_INPUT, "rhs");
    std::vector<float> x(n * n), w(n * n), y(n * n), ref(n * n);
    std::vector<double> eval, total, cpu;
    for (size_t step = 0; step < 55; ++step) {
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = float(int((i * 13 + i / 17 + step) % 5) - 2);
            w[i] = float(int((i * 7 + i / 11 + 3 * step) % 7) - 3);
        }
        auto accelerate = [&] {
            auto start = clock_t::now();
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dim, dim, dim, 1.f, x.data(),
                        dim, w.data(), dim, 0.f, ref.data(), dim);
            return us(start);
        };
        double c = 0;
        if (step % 2)
            c = accelerate();
        auto start = clock_t::now();
        s.write(lhs, x.data(), x.size());
        s.write(rhs, w.data(), w.size());
        auto t = clock_t::now();
        s.evaluate();
        double e = us(t);
        s.read(0, y.data(), y.size());
        double all = us(start);
        if (!(step % 2))
            c = accelerate();
        insist(y == ref, "matrix benchmark SGEMM mismatch");
        if (step >= 5) {
            eval.push_back(e);
            total.push_back(all);
            cpu.push_back(c);
        }
    }
    for (auto v : {&eval, &total, &cpu})
        std::sort(v->begin(), v->end());
    printf("%dx%dx%d, warm p50 / p95 us: evaluate %.1f / %.1f; write+eval+read %.1f / %.1f; "
           "Accelerate SGEMM %.1f / %.1f\n",
           dim, dim, dim, eval[24], eval[47], total[24], total[47], cpu[24], cpu[47]);
}
// Same dot products in three K-axis orders. Exact integer sums isolate cancellation
// from input/output rounding. The serial-half oracle rounds after every addition.
void accumulation_survey() {
    constexpr size_t m = 16, n = 32;
    for (size_t k : {32u, 128u, 256u}) {
        ane::session s(ane_matmul{m, n, k, 0, 0});
        std::vector<float> x(m * k), w(k * n), y(m * n), first(m * n);
        for (int order = 0; order < 3; ++order) {
            for (size_t p = 0; p < k; ++p) {
                size_t logical = order == 0   ? p
                                 : order == 1 ? (p == 1  ? k - 1
                                                 : p > 1 ? p - 1
                                                         : 0)
                                              : (p + 1) % k;
                for (size_t r = 0; r < m; ++r) {
                    int v = logical == 0       ? 2048
                            : logical + 1 == k ? -2048
                                               : ((r % 4 == 0 || (r + logical) % 3 != 0) ? 1 : -1);
                    x[r * k + p] = r % 2 ? -v : v;
                }
                for (size_t c = 0; c < n; ++c)
                    w[p * n + c] =
                        (logical == 0 || logical + 1 == k || c % 4 == 0 || (logical + c) % 5 != 0)
                            ? 1
                            : -1;
            }
            s.write(s.tensor_index(ANE_INPUT, "lhs"), x.data(), x.size());
            s.write(s.tensor_index(ANE_INPUT, "rhs"), w.data(), w.size());
            s.evaluate();
            s.read(0, y.data(), y.size());
            size_t exact = 0, serial = 0, discrim = 0, reordered = 0;
            float worst = 0;
            for (size_t r = 0; r < m; ++r)
                for (size_t c = 0; c < n; ++c) {
                    float half = 0;
                    int sum = 0;
                    for (size_t p = 0; p < k; ++p) {
                        int prod = int(x[r * k + p]) * int(w[p * n + c]);
                        sum += prod;
                        half = static_cast<_Float16>(half + float(prod));
                    }
                    size_t i = r * n + c;
                    insist(std::isfinite(y[i]), "unexpected nonfinite accumulator result");
                    if (!order)
                        first[i] = y[i];
                    reordered += y[i] != first[i];
                    exact += y[i] == sum;
                    serial += y[i] == half;
                    discrim += half != sum;
                    worst = std::max(worst, std::fabs(y[i] - float(sum)));
                }
            printf("K=%zu order=%d n=%zu exact=%zu serial-half=%zu references-disagree=%zu "
                   "order-changed=%zu max-abs-err=%.0f\n",
                   k, order, y.size(), exact, serial, discrim, reordered, worst);
            insist(exact == y.size() && !reordered && (order != 0 || discrim == y.size()),
                   "M4 accumulation regression");
        }
    }
}
void inspect_matmul_requests() {
    constexpr size_t m = 17, k = 32, n = 48;
    for (int tx : {0, 1})
        for (int ty : {0, 1}) {
            ane::session s(ane_matmul{m, n, k, tx, ty});
            auto a = s.tensor_index(ANE_INPUT, "lhs"), b = s.tensor_index(ANE_INPUT, "rhs");
            std::vector<float> lhs(m * k), rhs(k * n, 1), result(m * n);
            auto snapshot = [&](int evaluations) {
                auto d = s.inspect_request();
                printf("transpose %d/%d after %d evaluations: model mask %u stats object %d\n", tx,
                       ty, evaluations, d.model_mask, d.has_stats_object);
            };
            snapshot(0);
            s.write(b, rhs.data(), rhs.size());
            for (int step = 1; step <= 6; ++step) {
                std::fill(lhs.begin(), lhs.end(), float(step));
                s.write(a, lhs.data(), lhs.size());
                s.evaluate();
                snapshot(step);
                s.read(0, result.data(), result.size());
                insist(std::all_of(result.begin(), result.end(),
                                   [&](float v) { return v == float(k * step); }),
                       "inspected matmul result mismatch");
            }
        }
}
struct experiment {
    const char *name;
    void (*run)();
};
const experiment experiments[] = {
    {"multi-io", [] { pair_test(false); }},
    {"linear-training", linear_training_test},
    {"quantized-convolution", [] { quantized_test(false); }},
    {"accumulation", accumulation_survey},
    {"graph-boundary", [] { graph_boundary_test(false); }},
    {"weight-control", [] { weight_sweep(false, true); }},
    {"inspect-matmul", inspect_matmul_requests},
    {"compiler-options", compiler_options_test},
    {"bench-io", [] { pair_test(true); }},
    {"bench-links",
     [] {
         for (size_t w : {33, 1025, 4097})
             benchmark_link_handoff(w);
     }},
    {"bench-matmul",
     [] {
         for (int n : {32, 128, 256})
             matrix_benchmark(n);
     }},
    {"bench-quantized", [] { quantized_test(true); }},
    {"weight-sweep", [] { weight_sweep(false); }},
    {"weight-traffic", [] { weight_sweep(true); }},
    {"graph-traffic", [] { graph_boundary_test(true); }},
    {"spill-traffic", spill_traffic},
    {"energy", energy_test},
};
} // namespace

int main(int argc, char **argv) try {
    for (const auto &experiment : experiments) {
        if (argc != 2 || strcmp(argv[1], experiment.name))
            continue;
        char chip[128]{}, build[64]{};
        size_t nc = sizeof chip, nb = sizeof build;
        insist(!sysctlbyname("machdep.cpu.brand_string", chip, &nc, nullptr, 0) &&
                   !sysctlbyname("kern.osversion", build, &nb, nullptr, 0),
               "cannot identify host");
        // Measurement-only experiments compare against references computed on this
        // host, so they can run on any Apple silicon. Baseline comparisons stay
        // gated to the verified configuration (Apple M4 / 25G241).
        const char *measurements[] = {"bench-io", "bench-links", "bench-matmul", "energy"};
        bool measurement = false;
        for (const char *name : measurements)
            if (!strcmp(argv[1], name))
                measurement = true;
        if (measurement) {
            if (strncmp(chip, "Apple ", 6))
                printf("note: running measurement %s on %s / %s\n", argv[1], chip, build);
        } else if (strcmp(chip, "Apple M4") || strcmp(build, "25G241")) {
            printf("skipped: baselines are for Apple M4 / 25G241; found %s / %s\n", chip, build);
            return 77;
        }
        experiment.run();
        return 0;
    }
    const bool help = argc == 2 && !strcmp(argv[1], "--help");
    FILE *out = help ? stdout : stderr;
    fprintf(out, "usage: ane_runtime_characterization <experiment>\n");
    for (const auto &experiment : experiments)
        fprintf(out, "  %s\n", experiment.name);
    return help ? 0 : 2;
} catch (const std::exception &error) {
    fprintf(stderr, "runtime characterization: %s\n", error.what());
    return 1;
}
