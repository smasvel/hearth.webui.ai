#include <initializer_list>
#import <Metal/Metal.h>
#include <cstdio>

static id<MTLDevice> gpu;
static id<MTLLibrary> library;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipelines[31];
static id<MTLBuffer> dot_in_buf;
static id<MTLBuffer> dot_out_buf;

extern "C" int metal_init(const char *source) {
    @autoreleasepool {
        if (queue) return 0;
        gpu = MTLCreateSystemDefaultDevice();
        if (!gpu) return -1;
        NSError *error = nil;
        id<MTLLibrary> lib = [gpu newLibraryWithSource:[NSString stringWithUTF8String:source]
                                              options:nil error:&error];
        if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return -1; }
        library = lib;
        for (int k : {1,30,2,3,6,7,8,10,11,12,13,14}) {
            id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithFormat:@"dot_%d", k]];
            if (!f) return -1;
            pipelines[k] = [gpu newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[k] || pipelines[k].threadExecutionWidth != 32) return -1;
        }
        queue = [gpu newCommandQueue];
        return queue ? 0 : -1;
    }
}

extern "C" void *metal_upload(const void *bytes, size_t size) {
    @autoreleasepool {
        id<MTLBuffer> buffer = [gpu newBufferWithBytes:bytes length:size options:MTLResourceStorageModeShared];
        return (__bridge_retained void *)buffer;
    }
}

extern "C" void metal_release(void *ptr) { (void)CFBridgingRelease(ptr); }

extern "C" int metal_dot(int kind, void *ptr, const float *x, float *out, int rows, int cols, int batch) {
    @autoreleasepool {
        size_t in_bytes = size_t(cols) * batch * sizeof(float);
        size_t out_bytes = size_t(rows) * batch * sizeof(float);
        @synchronized(queue) {
            if (!dot_in_buf || dot_in_buf.length < in_bytes) {
                dot_in_buf = [gpu newBufferWithLength:in_bytes options:MTLResourceStorageModeShared];
            }
            if (!dot_out_buf || dot_out_buf.length < out_bytes) {
                dot_out_buf = [gpu newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
            }
            if (!dot_in_buf || !dot_out_buf) return -1;
            memcpy(dot_in_buf.contents, x, in_bytes);
            id<MTLCommandBuffer> cmd = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            uint32_t dims[4] = {uint32_t(rows), uint32_t(cols), uint32_t(batch), 0};
            [enc setComputePipelineState:pipelines[kind]];
            [enc setBuffer:(__bridge id<MTLBuffer>)ptr offset:0 atIndex:0];
            [enc setBuffer:dot_in_buf offset:0 atIndex:1];
            [enc setBuffer:dot_out_buf offset:0 atIndex:2];
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return -1;
            memcpy(out, dot_out_buf.contents, out_bytes);
            return 0;
        }
    }
}

// The Python plan owns all referenced buffers for the duration of a request.
static constexpr uint32_t OP_BARRIER   = 1u << 0;
static constexpr uint32_t OP_IF_SHORT  = 1u << 1;
static constexpr uint32_t OP_IF_LONG   = 1u << 2;
static constexpr uint32_t OP_SET_TOKEN = 1u << 3;
static constexpr uint32_t FLASH_SPLIT_THRESHOLD = 32;

struct Operation {
    void *pipeline;
    void *buffers[8];
    uint32_t groups, threads, width, param, stride, flags;
};

static NSMutableDictionary *steps;
extern "C" void *metal_pipeline(const char *name) {
    @autoreleasepool {
        NSString *key = [NSString stringWithUTF8String:name];
        @synchronized(queue) {
            if (!steps) steps = [NSMutableDictionary new];
            if (!steps[key]) {
                NSError *error=nil;
                id<MTLFunction> f = [library newFunctionWithName:key];
                if (!f) return nullptr;
                id<MTLComputePipelineState> p = [gpu newComputePipelineStateWithFunction:f error:&error];
                if (!p || p.threadExecutionWidth != 32) return nullptr;
                steps[key]=p;
            }
            return (__bridge void*)steps[key];
        }
    }
}

extern "C" void *metal_alloc(size_t bytes, const void *initial, size_t length) {
    @autoreleasepool {
        if (length > bytes) return nullptr;
        id<MTLBuffer> buffer = [gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (buffer && length) memcpy(buffer.contents, initial, length);
        return (__bridge_retained void*)buffer;
    }
}

extern "C" void *metal_contents(void *buf) {
    return buf ? ((__bridge id<MTLBuffer>)buf).contents : nullptr;
}

static id<MTLCommandBuffer> encode_graph(const Operation *ops, int count, uint32_t pos,
                                         uint32_t token, void *input, const float *x) {
    if (x && input) {
        id<MTLBuffer> in = (__bridge id<MTLBuffer>)input;
        memcpy(in.contents, x, in.length);
    }
    id<MTLCommandBuffer> cmd = [queue commandBufferWithUnretainedReferences];
    if (!cmd) return nil;
    id<MTLComputeCommandEncoder> enc =
        [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!enc) return nil;
    void *last_pipe = nullptr;
    static const NSUInteger zeros[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    id<MTLResource> dirty[16];
    NSUInteger ndirty = 0;
    for (int i = 0; i < count; ++i) {
        const Operation &op = ops[i];
        uint32_t f = op.flags;
        if ((f & OP_IF_SHORT) && pos >= FLASH_SPLIT_THRESHOLD) continue;
        if ((f & OP_IF_LONG) && pos < FLASH_SPLIT_THRESHOLD) continue;
        if ((f & OP_BARRIER) && ndirty) {
            [enc memoryBarrierWithResources:dirty count:ndirty];
            ndirty = 0;
        }
        uint32_t dims[4] = {pos, op.width, op.param, (f & OP_SET_TOKEN) ? token : op.stride};
        if (op.pipeline != last_pipe) {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)op.pipeline];
            last_pipe = op.pipeline;
        }
        [enc setBytes:dims length:sizeof(dims) atIndex:0];
        id<MTLBuffer> bufs[8];
        NSUInteger nb = 0;
        for (; nb < 8 && op.buffers[nb]; ++nb) {
            bufs[nb] = (__bridge id<MTLBuffer>)op.buffers[nb];
        }
        if (nb) {
            [enc setBuffers:bufs offsets:zeros withRange:NSMakeRange(1, nb)];
        }
        [enc dispatchThreadgroups:MTLSizeMake(op.groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(op.threads, 1, 1)];
        uint32_t wmask = (f >> 4) & 0xFFu;
        for (NSUInteger j = 0; j < nb && wmask; ++j, wmask >>= 1) {
            if (wmask & 1u) {
                id<MTLResource> r = bufs[j];
                bool seen = false;
                for (NSUInteger k = 0; k < ndirty; ++k) {
                    if (dirty[k] == r) { seen = true; break; }
                }
                if (!seen && ndirty < 16) dirty[ndirty++] = r;
            }
        }
    }
    [enc endEncoding];
    [cmd commit];
    return cmd;
}

extern "C" int metal_prefill_tokens(const Operation *ops, int count,
                                    const uint32_t *tokens, uint32_t pos0, int ntokens) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBufferWithUnretainedReferences];
        if (!cmd) return -1;
        id<MTLComputeCommandEncoder> enc =
            [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) return -1;
        void *last_pipe = nullptr;
        static const NSUInteger zeros[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        id<MTLResource> dirty[16];
        NSUInteger ndirty = 0;
        for (int t = 0; t < ntokens; ++t) {
            uint32_t pos = pos0 + uint32_t(t);
            uint32_t token = tokens[t];
            if (t > 0) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                ndirty = 0;
            }
            for (int i = 0; i < count; ++i) {
                const Operation &op = ops[i];
                uint32_t f = op.flags;
                if ((f & OP_IF_SHORT) && pos >= FLASH_SPLIT_THRESHOLD) continue;
                if ((f & OP_IF_LONG) && pos < FLASH_SPLIT_THRESHOLD) continue;
                if ((f & OP_BARRIER) && ndirty) {
                    [enc memoryBarrierWithResources:dirty count:ndirty];
                    ndirty = 0;
                }
                uint32_t dims[4] = {pos, op.width, op.param, (f & OP_SET_TOKEN) ? token : op.stride};
                if (op.pipeline != last_pipe) {
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)op.pipeline];
                    last_pipe = op.pipeline;
                }
                [enc setBytes:dims length:sizeof(dims) atIndex:0];
                id<MTLBuffer> bufs[8];
                NSUInteger nb = 0;
                for (; nb < 8 && op.buffers[nb]; ++nb) {
                    bufs[nb] = (__bridge id<MTLBuffer>)op.buffers[nb];
                }
                if (nb) {
                    [enc setBuffers:bufs offsets:zeros withRange:NSMakeRange(1, nb)];
                }
                [enc dispatchThreadgroups:MTLSizeMake(op.groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(op.threads, 1, 1)];
                uint32_t wmask = (f >> 4) & 0xFFu;
                for (NSUInteger j = 0; j < nb && wmask; ++j, wmask >>= 1) {
                    if (wmask & 1u) {
                        id<MTLResource> r = bufs[j];
                        bool seen = false;
                        for (NSUInteger k = 0; k < ndirty; ++k) {
                            if (dirty[k] == r) { seen = true; break; }
                        }
                        if (!seen && ndirty < 16) dirty[ndirty++] = r;
                    }
                }
            }
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "%s\n", cmd.error.localizedDescription.UTF8String);
            return -1;
        }
        return 0;
    }
}

extern "C" void *metal_submit(const Operation *ops, int count, uint32_t pos,
                              uint32_t token, void *input, const float *x) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = encode_graph(ops, count, pos, token, input, x);
        return cmd ? (__bridge_retained void *)cmd : nullptr;
    }
}

extern "C" int metal_wait(void *handle) {
    @autoreleasepool {
        if (!handle) return -1;
        id<MTLCommandBuffer> cmd = (__bridge_transfer id<MTLCommandBuffer>)handle;
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "%s\n", cmd.error.localizedDescription.UTF8String);
            return -1;
        }
        return 0;
    }
}

extern "C" int metal_decode(const Operation *ops, int count, uint32_t pos,
                            uint32_t token, void *input, const float *x) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = encode_graph(ops, count, pos, token, input, x);
        if (!cmd) return -1;
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "%s\n", cmd.error.localizedDescription.UTF8String);
            return -1;
        }
        return 0;
    }
}
