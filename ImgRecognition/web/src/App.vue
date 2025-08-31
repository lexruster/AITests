<template>
  <div class="min-h-screen bg-slate-50 text-slate-900">
    <div class="max-w-3xl mx-auto p-6 space-y-6">
      <h1 class="text-2xl font-semibold">Shape Recognition</h1>
      <div class="p-4 bg-white rounded-lg shadow border border-slate-200">
        <label class="block text-sm font-medium mb-2">Upload image</label>

        <!-- Dropzone -->
        <div
          class="flex flex-col items-center justify-center gap-2 border-2 border-dashed rounded-lg p-8 text-slate-600 hover:bg-slate-50 cursor-pointer"
          :class="isDragOver ? 'border-blue-400 bg-blue-50/30' : 'border-slate-300'"
          @dragover.prevent="onDragOver"
          @dragleave.prevent="onDragLeave"
          @drop.prevent="onDrop"
          @click="openFileDialog"
        >
          <div class="text-sm">Drag & drop an image here, or click to browse</div>
          <div class="text-xs text-slate-400">PNG, JPG, JPEG, BMP</div>
          <input ref="fileInput" type="file" accept="image/*" class="hidden" @change="onFileChange" />
        </div>

        <div v-if="previewUrl" class="mt-4">
          <img :src="previewUrl" alt="preview" class="max-h-64 rounded border" />
        </div>
        <div class="mt-4 flex items-center gap-3">
          <button @click="predict" :disabled="!file || isLoading" class="px-4 py-2 rounded bg-blue-600 text-white disabled:opacity-50">
            {{ isLoading ? 'Predicting...' : 'Predict' }}
          </button>
          <span v-if="error" class="text-red-600 text-sm">{{ error }}</span>
        </div>
      </div>

      <div v-if="result" class="p-4 bg-white rounded-lg shadow border border-slate-200">
        <h2 class="text-lg font-semibold mb-3">Result</h2>
        <div class="grid grid-cols-2 gap-2 text-sm">
          <div v-for="(p, name) in result.probs" :key="name" class="flex justify-between border rounded p-2">
            <span class="font-medium">{{ name }}</span>
            <span>
              <span :class="result.tags[name] ? 'text-green-700 font-semibold' : 'text-slate-500'">
                {{ (p as number).toFixed(3) }}
              </span>
              <span class="ml-2 text-xs text-slate-500">{{ result.tags[name] ? 'YES' : 'NO' }}</span>
            </span>
          </div>
        </div>
        <div class="mt-3 text-xs text-slate-500">threshold: {{ result.threshold }}</div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'

const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000'

const file = ref<File | null>(null)
const previewUrl = ref<string | null>(null)
const isLoading = ref(false)
const error = ref<string | null>(null)
const result = ref<{ probs: Record<string, number>, tags: Record<string, boolean>, threshold: number } | null>(null)

const fileInput = ref<HTMLInputElement | null>(null)
const isDragOver = ref(false)

function openFileDialog() {
  fileInput.value?.click()
}

function onDragOver() {
  isDragOver.value = true
}

function onDragLeave() {
  isDragOver.value = false
}

function setFile(f: File | null) {
  file.value = f
  result.value = null
  error.value = null
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  previewUrl.value = f ? URL.createObjectURL(f) : null
}

function onDrop(e: DragEvent) {
  isDragOver.value = false
  const f = e.dataTransfer?.files?.[0] || null
  if (f) setFile(f)
}

function onFileChange(e: Event) {
  const input = e.target as HTMLInputElement
  const f = input.files?.[0] || null
  setFile(f)
}

async function predict() {
  if (!file.value) return
  isLoading.value = true
  error.value = null
  result.value = null
  try {
    const form = new FormData()
    form.append('file', file.value)
    const res = await fetch(`${API_BASE}/predict`, { method: 'POST', body: form })
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    const data = await res.json()
    result.value = data
  } catch (e: any) {
    error.value = e?.message || 'Prediction failed'
  } finally {
    isLoading.value = false
  }
}
</script>
