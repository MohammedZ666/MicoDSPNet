#pragma once
#include <Arduino.h>
#include <Chirale_TensorFlowLite.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>

tflite::AllOpsResolver tflOpsResolver;
const tflite::Model* tflModel = nullptr;
tflite::MicroInterpreter* tflInterpreter = nullptr;
TfLiteTensor* tflInputTensor = nullptr;
TfLiteTensor* tflOutputTensor = nullptr;

int tensorLength(const TfLiteTensor* t) {
  return t->type == kTfLiteInt8 ? t->bytes : t->bytes / sizeof(float);
}

bool modelInit(const unsigned char* model, byte* tensorArena, int tensorArenaSize) {
  tflModel = tflite::GetModel(model);
  if (tflModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema version mismatch!");
    return false;
  }
  tflInterpreter = new tflite::MicroInterpreter(tflModel, tflOpsResolver, tensorArena, tensorArenaSize);
  if (tflInterpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("TfLite: failed to allocate tensors");
    return false;
  }
  tflInputTensor = tflInterpreter->input(0);
  tflOutputTensor = tflInterpreter->output(0);
  return true;
}

bool modelSetInput(float inputValue, int index) {
  if (tflInputTensor == nullptr || index >= tensorLength(tflInputTensor)) {
    Serial.println("Input tensor index out of range!");
    return false;
  }
  if (tflInputTensor->type == kTfLiteInt8) {
    int quantizedValue = lroundf(inputValue / tflInputTensor->params.scale) + tflInputTensor->params.zero_point;
    tflInputTensor->data.int8[index] = constrain(quantizedValue, -128, 127);
  } else {
    tflInputTensor->data.f[index] = inputValue;
  }

  return true;
}

bool modelRunInference() {
  TfLiteStatus invokeStatus = tflInterpreter->Invoke();
  if (invokeStatus != kTfLiteOk) {
    return false;
  }
  return true;
}

float modelGetOutput(int index) {
  if (tflOutputTensor == nullptr || index >= tensorLength(tflOutputTensor)) {
    Serial.println("Output tensor index out of range!");
    return -1;
  }
  if (tflOutputTensor->type == kTfLiteInt8) {
    float deQuantizedValue = (tflOutputTensor->data.int8[index] - tflOutputTensor->params.zero_point) * tflOutputTensor->params.scale;
    return deQuantizedValue;
  }
  return tflOutputTensor->data.f[index];
}

size_t getModelArenaUsedBytes() {
  return tflInterpreter ? tflInterpreter->arena_used_bytes() : 0;
}