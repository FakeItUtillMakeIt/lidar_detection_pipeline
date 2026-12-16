#include "nodes/infer/sscrs/semantic_branch.hpp"

#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

namespace sscrs {

namespace detail {

namespace {

void logError(const std::string& message) {
    std::fprintf(stderr, "[semanticBranchForward] %s\n", message.c_str());
}

bool checkTensor(const WeightStore& weights, const std::string& name,
                 std::initializer_list<int> expected_shape) {
    if (!weights.has(name)) {
        logError("missing weight tensor: " + name);
        return false;
    }
    const std::vector<int> shape = weights.shape(name);
    const std::vector<int> expected(expected_shape);
    if (shape != expected) {
        logError("unexpected shape for weight tensor: " + name);
        return false;
    }
    if (weights.getDevicePtr(name) == nullptr) {
        logError("weight tensor has no device storage: " + name);
        return false;
    }
    return true;
}

bool checkBatchNorm(const WeightStore& weights, const std::string& prefix,
                    int channels) {
    return checkTensor(weights, prefix + "weight", {channels}) &&
           checkTensor(weights, prefix + "bias", {channels}) &&
           checkTensor(weights, prefix + "running_mean", {channels}) &&
           checkTensor(weights, prefix + "running_var", {channels});
}

bool checkBasicBlock(const WeightStore& weights, const std::string& prefix,
                     int channels) {
    if (!checkTensor(weights, prefix + "layers_in.0.weight",
                     {channels, 1, 1, 1, channels})) {
        return false;
    }
    if (!checkBatchNorm(weights, prefix + "layers_in.1.", channels)) {
        return false;
    }
    if (!checkTensor(weights, prefix + "layers.0.weight",
                     {channels, 3, 3, 3, channels})) {
        return false;
    }
    if (!checkBatchNorm(weights, prefix + "layers.1.", channels)) {
        return false;
    }
    if (!checkTensor(weights, prefix + "layers.3.weight",
                     {channels, 3, 3, 3, channels})) {
        return false;
    }
    if (!checkBatchNorm(weights, prefix + "layers.4.", channels)) {
        return false;
    }
    return true;
}

bool checkSgfe(const WeightStore& weights, const std::string& prefix,
               int reduce_channels, int output_channels) {
    const int half = reduce_channels / 2;
    if (!checkTensor(weights, prefix + "feature_reduce.weight",
                     {reduce_channels, reduce_channels})) {
        return false;
    }
    if (!checkTensor(weights, prefix + "feature_reduce.bias", {reduce_channels})) {
        return false;
    }
    for (int j = 0; j < 4; ++j) {
        const std::string index = std::to_string(j);
        if (!checkTensor(weights, prefix + "fc_list." + index + ".0.weight",
                         {half, reduce_channels})) {
            return false;
        }
        if (!checkTensor(weights, prefix + "fc_list." + index + ".0.bias", {half})) {
            return false;
        }
        if (!checkTensor(weights, prefix + "fcs." + index + ".0.weight",
                         {half, half})) {
            return false;
        }
        if (!checkTensor(weights, prefix + "fcs." + index + ".0.bias", {half})) {
            return false;
        }
    }
    // Upstream defines scale_selection but does not call it in forward; still
    // validate its presence/shape as part of the sem_branch state_dict contract.
    if (!checkTensor(weights, prefix + "scale_selection.0.weight",
                     {reduce_channels, 2 * reduce_channels})) {
        return false;
    }
    if (!checkTensor(weights, prefix + "scale_selection.0.bias",
                     {reduce_channels})) {
        return false;
    }
    if (!checkTensor(weights, prefix + "fc.0.weight", {half, half})) {
        return false;
    }
    if (!checkTensor(weights, prefix + "out_fc.weight",
                     {reduce_channels, half})) {
        return false;
    }
    if (!checkTensor(weights, prefix + "linear_output.0.weight",
                     {reduce_channels, 2 * reduce_channels})) {
        return false;
    }
    if (!checkTensor(weights, prefix + "linear_output.2.weight",
                     {output_channels, reduce_channels})) {
        return false;
    }
    if (!checkTensor(weights, prefix + "linear_output.2.bias",
                     {output_channels})) {
        return false;
    }
    return true;
}

}  // namespace

bool validateSemanticBranchWeights(const WeightStore& weights) {
    const int channels[3] = {32, 64, 128};
    for (int i = 0; i < 3; ++i) {
        const std::string stage = std::to_string(i + 1);
        if (!checkBasicBlock(weights,
                             "sem_branch.conv" + stage +
                                 "_block.spconv_layers.0.",
                             channels[i])) {
            return false;
        }
        if (!checkSgfe(weights, "sem_branch.proj" + stage + "_block.",
                       channels[i], 2 * channels[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace detail

}  // namespace sscrs
