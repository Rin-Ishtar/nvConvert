#pragma once

#include "EffectProcessor.h"

#include <memory>

std::unique_ptr<FrameEffect> createNvidiaVideoEffect(const EffectOptions &options);
