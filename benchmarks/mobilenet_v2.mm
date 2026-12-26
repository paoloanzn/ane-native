#import <CoreML/CoreML.h>
#import <Metal/Metal.h>
#include <ane/ane.hpp>
#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Image = std::array<float, 3 * 224 * 224>;
using Scores = std::array<float, 1000>;
using Predict = void (^)(const Image &, Scores &);

void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
void check(id value, NSError *error) {
    if (!value) {
        const char *why = error.localizedDescription.UTF8String;
        throw std::runtime_error(why ? why : "Core ML returned no result");
    }
}

template<MLComputeUnits units>
Predict core_ml(NSURL *url) {
    MLModelConfiguration *config = [MLModelConfiguration new];
    config.computeUnits = units;
    NSError *error = nil;
    MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
    check(model, error);
    return ^(const Image &image, Scores &scores) {
        NSError *err = nil;
        // The input is borrowed only for this synchronous prediction.
        MLMultiArray *array = [[MLMultiArray alloc] initWithDataPointer:const_cast<float *>(image.data())
                                                                  shape:@[ @1, @3, @224, @224 ]
                                                               dataType:MLMultiArrayDataTypeFloat32
                                                                strides:@[ @150528, @50176, @224, @1 ]
                                                            deallocator:nil
                                                                  error:&err];
        check(array, err);
        MLDictionaryFeatureProvider *in =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"image" : array} error:&err];
        check(in, err);
        id<MLFeatureProvider> result = [model predictionFromFeatures:in error:&err];
        check(result, err);
        MLMultiArray *out = [result featureValueForName:@"scores"].multiArrayValue;
        require(out.dataType == MLMultiArrayDataTypeFloat32 && [out.shape isEqual:@[ @1, @1000, @1, @1 ]],
                "unexpected Core ML output");
        [out getBytesWithHandler:^(const void *bytes, NSInteger size) {
            NSInteger stride = out.strides[1].integerValue;
            require(stride > 0 && size / NSInteger(sizeof(float)) > 999 * stride, "invalid output strides");
            auto *p = static_cast<const float *>(bytes);
            for (size_t i = 0; i < scores.size(); ++i)
                scores[i] = p[i * stride];
        }];
    };
}

Predict native(NSURL *url) {
    auto read = [&](NSString *path) {
        NSError *err = nil;
        NSData *bytes = [NSData dataWithContentsOfURL:[url URLByAppendingPathComponent:path]
                                              options:NSDataReadingMappedIfSafe
                                                error:&err];
        check(bytes, err);
        return bytes;
    };
    // Submit high-level MIL source and its original weights, never a compiled device binary.
    NSData *mil = read(@"model.mil"), *blob = read(@"weights/weight.bin");
    ane_weight w{"weight.bin", blob.bytes, blob.length};
    auto s =
        std::make_shared<ane::session>(ane_program{static_cast<const char *>(mil.bytes), mil.length, &w, 1});
    require(s->count(ANE_INPUT) == 1 && s->count(ANE_OUTPUT) == 1, "unexpected SDK tensor count");
    auto x = s->info(ANE_INPUT, 0), y = s->info(ANE_OUTPUT, 0);
    require(x.channels == 3 && x.height == 224 && x.width == 224 && y.elements == 1000,
            "unexpected SDK tensor layout");
    return ^(const Image &image, Scores &scores) {
        s->write(0, image.data(), image.size());
        s->evaluate();
        s->read(0, scores.data(), scores.size());
    };
}

// Register implementations here. The clock, input stream, and reference are not part of this interface.
struct Implementation {
    const char *name;
    Predict (*open)(NSURL *);
};
constexpr Implementation implementations[] = {
    {"Core ML CPU", core_ml<MLComputeUnitsCPUOnly>},
    {"Core ML CPU + ANE", core_ml<MLComputeUnitsCPUAndNeuralEngine>},
    {"ane-native", native},
};
struct Result {
    const char *name;
    Predict predict;
    std::vector<double> ms;
    std::string error;
};

void validate(const Scores &scores, const Scores &reference) {
    double squared_error = 0;
    for (size_t i = 0; i < scores.size(); ++i) {
        double e = double(scores[i]) - reference[i];
        require(std::isfinite(e) && std::abs(e) <= 0.25, "logit outside absolute tolerance");
        squared_error += e * e;
    }
    require(std::sqrt(squared_error / scores.size()) <= 0.05, "logits outside RMS tolerance");
    auto best = std::max_element(scores.begin(), scores.end()) - scores.begin();
    require(*std::max_element(reference.begin(), reference.end()) - reference[best] <= 0.1f,
            "predicted class disagrees with reference");
}

int benchmark(NSURL *url, const char *seed, int warmup, int measured) {
    using Clock = std::chrono::steady_clock;
    require(warmup > 0 && warmup <= 100 && measured > 0 && measured <= 10000, "invalid sample counts");
    std::vector<Result> results;
    for (auto impl : implementations) {
        Result r{impl.name, nil, {}, {}};
        try {
            r.predict = impl.open(url);
        } catch (const std::exception &e) {
            r.error = e.what();
        }
        results.push_back(std::move(r));
    }
    Image image;
    Scores reference, scores;
    for (int i = 0; i < warmup + measured; ++i) {
        require(fread(image.data(), sizeof(image), 1, stdin) == 1 &&
                    fread(reference.data(), sizeof(reference), 1, stdin) == 1,
                "incomplete input stream");
        for (size_t j = 0; j < results.size(); ++j)
            @autoreleasepool {
                auto &r = results[(i + j) % results.size()];
                if (!r.error.empty())
                    continue;
                try {
                    scores.fill(std::numeric_limits<float>::quiet_NaN());
                    auto start = Clock::now();
                    r.predict(image, scores);
                    auto end = Clock::now();
                    validate(scores, reference);
                    if (i >= warmup)
                        r.ms.push_back(std::chrono::duration<double, std::milli>(end - start).count());
                } catch (const std::exception &e) {
                    r.error = "image " + std::to_string(i + 1) + ": " + e.what();
                }
            }
    }
    require(getchar() == EOF && !ferror(stdin), "unexpected input data");
    char chip[128] = "unknown chip";
    size_t n = sizeof(chip);
    sysctlbyname("machdep.cpu.brand_string", chip, &n, nullptr, 0);
    printf("MobileNetV2 | %s | %s | batch 1 | %d images | seed %s\n", chip,
           NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String, measured, seed);
    bool ok = true;
    for (auto &r : results) {
        if (!r.error.empty()) {
            printf("%-17s INVALID: %s\n", r.name, r.error.c_str());
            ok = false;
        } else {
            std::sort(r.ms.begin(), r.ms.end());
            double median = (r.ms[(r.ms.size() - 1) / 2] + r.ms[r.ms.size() / 2]) / 2;
            printf("%-17s %.3f ms/image\n", r.name, median);
        }
    }
    return ok ? 0 : 1;
}
int metal_benchmark() {
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    auto consumers = [dev newCommandQueue];
    ane::graph g;
    auto x = g.input("x", {16, 32, 127});
    g.output("y", g.relu(x));
    auto model = g.open();
    require(model.info(ANE_INPUT, 0).dtype == ANE_FP16 && model.info(ANE_OUTPUT, 0).dtype == ANE_FP16,
            "unexpected transport type");
    struct Slot {
        ane::flight flight;
        id<MTLCommandBuffer> consumer;
        id<MTLBuffer> result;
        uint8_t expected{};
    };
    std::vector<Slot> slots;
    for (int i = 0; i < 3; ++i) {
        ane::flight flight(model, (__bridge void *)dev);
        auto bytes = flight.tensor(ANE_OUTPUT, 0).layout.batch_bytes;
        auto result = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        require(result != nil, "missing output buffer");
        slots.push_back({std::move(flight), nil, result});
    }
    auto retire = [](Slot &s) {
        if (!s.consumer)
            return;
        [s.consumer waitUntilCompleted];
        require(s.consumer.status == MTLCommandBufferStatusCompleted && s.flight.wait(2000000000),
                "Metal or ANE completion failed");
        auto &t = s.flight.tensor(ANE_OUTPUT, 0).layout;
        auto bytes = static_cast<const uint8_t *>(s.result.contents);
        for (size_t c = 0; c < t.channels; ++c)
            for (size_t y = 0; y < t.height; ++y) {
                auto row = bytes + c * t.plane_bytes + y * t.row_bytes;
                require(row[0] == s.expected && row[t.width * 2 - 1] == s.expected,
                        "incorrect GPU result or pitch");
            }
        s.consumer = nil;
    };
    uint64_t value = 0;
    for (int mode : {-1, 0, 1, 2}) {
        int iterations = mode < 0 ? 9 : 180;
        auto start = std::chrono::steady_clock::now();
        double submit_us = 0;
        for (int i = 0; i < iterations; ++i) @autoreleasepool {
            auto &s = slots[i % (mode == 2 ? 3 : 1)];
            retire(s);
            auto &in = s.flight.tensor(ANE_INPUT, 0), &out = s.flight.tensor(ANE_OUTPUT, 0);
            auto a = (__bridge id<MTLBuffer>)in.buffer, b = (__bridge id<MTLBuffer>)out.buffer;
            auto ready = (__bridge id<MTLSharedEvent>)in.event, done = (__bridge id<MTLSharedEvent>)out.event;
            auto cb = [queue commandBuffer];
            auto enc = [cb blitCommandEncoder];
            ++value;
            uint8_t input = 32 + value % 23;
            s.expected = value % 2 ? input : 0;
            [enc fillBuffer:a range:NSMakeRange(0, a.length) value:value % 2 ? input : input | 128];
            [enc endEncoding];
            [cb encodeSignalEvent:ready value:value];
            [cb commit];
            if (mode == 0)
                [cb waitUntilCompleted];
            auto before = std::chrono::steady_clock::now();
            s.flight.submit(value);
            submit_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-before).count();
            if (mode == 0)
                require(s.flight.wait(2000000000), "ANE timeout");
            // A wait on the producer queue would serialize the next flight.
            s.consumer = [consumers commandBuffer];
            [s.consumer encodeWaitForEvent:done value:value];
            enc = [s.consumer blitCommandEncoder];
            [enc copyFromBuffer:b sourceOffset:0 toBuffer:s.result destinationOffset:0 size:s.result.length];
            [enc endEncoding];
            [s.consumer commit];
        }
        for (auto &s : slots)
            retire(s);
        auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count();
        if (mode >= 0)
            printf("%s: %.1f us/request, %.1f us submit (%d requests)\n",
                   mode == 0 ? "host waits" : mode == 1 ? "shared events" : "three flights",
                   us / iterations, submit_us / iterations, iterations);
    }
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc == 2 && std::string(argv[1]) == "--metal")
                return metal_benchmark();
            require(argc == 5, "use benchmarks/run.sh to prepare the input stream");
            return benchmark([NSURL fileURLWithPath:@(argv[1])], argv[2], std::stoi(argv[3]),
                             std::stoi(argv[4]));
        } catch (const std::exception &e) {
            fprintf(stderr, "benchmark: %s\n", e.what());
            return 1;
        }
    }
}
