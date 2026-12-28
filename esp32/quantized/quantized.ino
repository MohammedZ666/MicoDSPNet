/* Copyright 2024 Chirale, TensorFlow Authors. All Rights Reserved.

This sketch is derived from the classic Hello World example of the general 
TensorFlow Lite Micro library. It has been adapted and simplified by Chirale 
to conform to the typical style of Arduino sketches. 
It has been tested on an Arduino Nano 33 BLE.
The sketch implements a Deep Neural Network pre-trained on calculating 
the function sin(x). 
By sending a value between 0 and 2*Pi via the Serial Monitor, 
both the value inferred by the DNN model and the actual value 
calculated using the Arduino math library are displayed.

It shows how to use ArduTFlite Library to run a TensorFlow Lite model.

For more information read the library documentation 
at: https://github.com/spaziochirale/ArduTFLite

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// include main library header file
#include <ArduTFLiteOverloaded.h>
#include "esp_heap_caps.h"
#include <WiFi.h>

// include static array definition of pre-trained model
#include "model_q.h"

// Replace with your network credentials
const char* ssid = "<YOUR SSID>";
const char* password = "<YOUR PASSWORD>";


// The Tensor Arena memory area is used by TensorFlow Lite to store input, output and intermediate tensors
// It must be defined as a global array of byte (or u_int8 which is the same type on Arduino)
// The Tensor Arena size must be defined by trials and errors. We use here a quite large value.
// The alignas(16) directive is used to ensure that the array is aligned on a 16-byte boundary,
// this is important for performance and to prevent some issues on ARM microcontroller architectures.

constexpr int kTensorArenaSize = 3 * 1024 * 1024;
constexpr int input_size = 100 * 100 * 3;
constexpr int output_size = 6;
uint8_t* tensor_arena = nullptr;
uint8_t img_buffer[input_size];
int image_count = 0;
// Create a web server object
WiFiServer server(80);

void setup() {
  // Initialize serial communications and wait for Serial Monitor to be opened
  Serial.begin(9600);
  while (!Serial)
    ;

  if (!psramInit()) {
    Serial.println("PSRAM initialization failed!");
    while (true) {
      delay(1000);
    }
  } else {
    Serial.printf("Total DRAM Found: %u\n", ESP.getHeapSize());
    Serial.printf("Total PSRAM Found: %u\n", ESP.getPsramSize());
  }

  tensor_arena = (uint8_t*)heap_caps_aligned_alloc(16, kTensorArenaSize, MALLOC_CAP_SPIRAM);
  // img_buffer = (uint8_t*)heap_caps_aligned_alloc(16, input_size, MALLOC_CAP_SPIRAM);

  if (tensor_arena == nullptr) {
    Serial.println("Failed to allocate tensor_arena in PSRAM!");
    while (true) {
      delay(1000);
    }
  }

  Serial.println("Initializing TensorFlow Lite Micro Interpreter...");
  if (!modelInit(model, tensor_arena, kTensorArenaSize)) {
    Serial.println("Model initialization failed!");
    while (true) {
      delay(1000);
    }
  } else {
    Serial.printf("Minimum free DRAM after model init: %u\n", ESP.getMinFreeHeap());
    Serial.printf("Utilized PSRAM after model init: %zu\n", getModelArenaUsedBytes());    
  }
  Serial.println("Model initialization done.");


  // Connect to Wi-Fi network
  Serial.print("Connecting to ");
  Serial.println(ssid);
  // WiFi.setTxPower(WIFI_POWER_8_5dBm);  // Lower Wi-Fi TX power to reduce current spikes
  WiFi.begin(ssid, password);
  WiFi.setSleep(false);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("");
  Serial.println("WiFi connected.");
  Serial.println("IP address: ");
  Serial.println(WiFi.localIP());
  server.begin();
  Serial.println("Server started!");
  Serial.println("");
}

bool readImageBytes(WiFiClient& client, uint8_t* buffer, unsigned long timeout = 5000) {
  size_t total_read = 0;
  unsigned long start = millis();

  while (total_read < input_size) {  // loop while the client's connected
    if (client.available()) {        // if there's bytes to read from the client,
      int n = client.read(buffer + total_read, input_size - total_read);
      if (n > 0) {
        total_read += n;
        start = millis();
      }
    } else if (!client.connected() || millis() - start > timeout)
      return false;
    else
      delay(1);
  }
  return true;
}

void loop() {

  WiFiClient client = server.available();

  if (!client) {
    delay(5);
    return;
  }

  if (!readImageBytes(client, img_buffer)) {
    Serial.println("Error reading image");
    client.println("ERROR_READ");
    client.stop();
    return;
  }

  // Set model input
  for (int i = 0; i < input_size; i++) {
    modelSetInput(img_buffer[i] / 255.0f, i);
  }

  // Run inference, and report if an error occurs
  unsigned long start = millis();
  if (!modelRunInference()) {
    Serial.println("RunInference Failed!");
    client.println("ERROR_INFER");
    client.stop();
    return;
  }

  unsigned long infer_time = millis() - start;
  unsigned long stack_peak = getArduinoLoopTaskStackSize() - uxTaskGetStackHighWaterMark(NULL);  // from https://github.com/espressif/arduino-esp32/blob/master/libraries/ESP32/examples/ArduinoStackSize/ArduinoStackSize.ino
  unsigned long heap_dram_peak = ESP.getHeapSize() - ESP.getMinFreeHeap();
  unsigned long arena_used = getModelArenaUsedBytes();

  float max = -1.0f;
  int max_ind = -1.0f;

  for (int i = 0; i < output_size; i++) {
    float y = modelGetOutput(i);
    if (y > max) {
      max = y;
      max_ind = i;
    }
  }
  String res = "{\"max_ind\": " + String(max_ind) + ", "
               + "\"inference\": " + String(infer_time) + ", "
               + "\"stack_peak\": " + String(stack_peak) + ", "
               + "\"heap_dram_peak\": " + String(heap_dram_peak) + ", "
               + "\"arena_used\": " + String(arena_used)
               + "}";

  client.println(res);
  client.stop();
  Serial.printf("%.3f took for the %dth inference with free PSRAM %u bytes\n", infer_time / 1000.0, ++image_count, ESP.getFreePsram());
}