I want to build the automotive oriented edge ai project i.e incabin voice assistant. The main objective of this project to learn the actual production grade edge ai pipeline developement process, by doing everything hands-on. I wan to leran everything from basics from planning out the the features of projects, planning directory structure, requirements, dependencies, project arcietecture, the design of the whole system, why we are choosing this design method, all the code logic build utilities, AI stack, AI ML algos, understanding hardware constrains everything from scratch and basics, step by step I want to learn with you, your job is not just build the whole project you own and serve me but actually teching me evry step, every methodology, why we are doing what to do next, Everthing I want to learn step by step incrementally. We will not just code everything and whole project at a time but step by step. These are the guidelines for the development of this project now I will tell you project in short then we will plan it out and start one by one, with focusing on learning every code logic. okay,

Project in short:

Project 1: Offline in-cabin voice assistant on your laptop 

What: A fully offline pipeline of wake word → ASR → intent → TTS, simulating an in-car assistant ("set temperature to 22", "navigate home", "turn on seat heater").

Stack:

Wake word: openWakeWord or Porcupine
ASR: whisper.cpp or faster-whisper (quantized tiny/base), or Vosk or Moonshine for streaming
Intent: a rule-based parser plus a small fine-tuned classifier, with a tiny quantized LLM (Qwen/Phi via llama.cpp) as an optional stretch
TTS: Piper
Packaging: Python with C++ bindings for the hot path, plus a Docker image

What makes it stand out:

Benchmark tables: WER, end-to-end latency (speech end to response start), RAM, and CPU use for FP32 vs INT8 and different model sizes
Noise robustness: test with recorded car noise mixed in at different SNRs
Streaming and VAD, with partial transcripts and barge-in handling
Latency budget breakdown per stage, shown as a chart in the README
