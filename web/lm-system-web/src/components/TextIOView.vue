<script setup lang="ts">
import { ref, computed, onMounted, onBeforeUnmount, nextTick } from 'vue'
import type { Parameter } from '../configurationTypes'
import { server } from '../settings'

const props = defineProps<{
  parameters: Parameter[]
  selectedConfiguration: string
  selectedStrategy: string
  selectedSmoothing: string
}>()

const spinnerVisible = ref(false)
const isGenerating = ref(false)
const inputText = ref('It was a bright cold day in April, and the clocks were striking thirteen.')
const outputText = ref('')

// Add ref for the output textarea to avoid fragile querySelector
const outputTextarea = ref<HTMLTextAreaElement>()

const inputTextareaHeight = computed(() => {
  // 82 is the max for the last line to not have clipping. 100 for all following
  const lines: number = Math.floor((inputText.value.length - 178) / 200) + 1
  return lines * 23 + 25
})

const outputTextareaHeight = computed(() => {
  // 82 is the max for the last line to not have clipping. 100 for all following
  const lines: number = Math.floor((inputText.value.length - 178) / 200) + 1
  return lines * 23 + 25
})

// Clean up on component unmount
onBeforeUnmount(() => {
  // No specific cleanup needed for fetch-based streaming
})

async function submit() {
  // Clear previous output
  outputText.value = ''
  spinnerVisible.value = true
  isGenerating.value = true

  try {
    // Try SSE streaming first (for token-by-token generation)
    if (await useSSEStreaming()) {
      // SSE streaming handled in useSSEStreaming()
    } else {
      // Fallback to regular API if SSE fails
      await useFetchAPI()
    }
  } catch (error: any) {
    outputText.value = 'Error: ' + error.message
    spinnerVisible.value = false
    isGenerating.value = false
  }
}

async function useSSEStreaming(): Promise<boolean> {
  if (!server) {
    console.error('Server URL is not defined.')
    return false
  }

  try {
    // Prepare the request body
    const param = props.parameters.map((param) => [param.name, param.value])
    param.push(['strategy', props.selectedStrategy])
    if (props.selectedSmoothing !== 'none') {
      param.push(['smoothing_method', props.selectedSmoothing])
    }

    const body = {
      generate: {
        trained_model_name: props.selectedConfiguration,
        prompt: inputText.value,
      },
      generation_config: Object.fromEntries(param),
    }

    // Send POST request to initiate streaming
    const response = await fetch(server + '/stream/generate', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
    })

    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`)
    }

    // Process the streaming response
    const reader = response.body?.getReader()
    if (!reader) {
      throw new Error('No response body reader available')
    }

    const decoder = new TextDecoder()
    let buffer = ''

    // Process the stream
    const processStream = async () => {
      try {
        while (true) {
          const { done, value } = await reader.read()

          if (done) {
            isGenerating.value = false
            spinnerVisible.value = false
            break
          }

          // Decode the chunk and add to buffer
          buffer += decoder.decode(value, { stream: true })

          // Process complete SSE messages
          const lines = buffer.split('\n\n')
          buffer = lines.pop() || '' // Keep incomplete message in buffer

          for (const line of lines) {
            if (line.startsWith('data: ')) {
              try {
                const data = JSON.parse(line.substring(6))

                if (data.token) {
                  outputText.value += data.token

                  // Auto-scroll using Vue ref instead of fragile querySelector
                  await nextTick() // Wait for DOM update
                  if (outputTextarea.value) {
                    outputTextarea.value.scrollTop = outputTextarea.value.scrollHeight
                  }
                } else if (data.done) {
                  isGenerating.value = false
                  spinnerVisible.value = false
                  return
                } else if (data.error) {
                  outputText.value = 'Error: ' + data.error
                  isGenerating.value = false
                  spinnerVisible.value = false
                  return
                }
              } catch (parseError) {
                console.error('Error parsing SSE data:', parseError)
              }
            }
          }
        }
      } catch (error) {
        console.error('Error processing stream:', error)
        isGenerating.value = false
        spinnerVisible.value = false
      }
    }

    // Start processing the stream
    processStream()
    return true
  } catch (error) {
    console.error('Failed to establish SSE connection:', error)
    return false
  }
}

async function useFetchAPI() {
  // Fallback to regular API
  if (!server) {
    console.error('Server URL is not defined.')
    return
  }

  const url = new URL('\generate', server)
  const param = props.parameters.map((param) => [param.name, param.value])
  param.push(['strategy', props.selectedStrategy])
  if (props.selectedSmoothing !== 'none') {
    param.push(['smoothing_method', props.selectedSmoothing])
  }
  const body = {
    generate: {
      trained_model_name: props.selectedConfiguration,
      prompt: inputText.value,
    },
    generation_config: Object.fromEntries(param),
  }
  console.log(body)
  const payload = JSON.stringify(body)
  const response = await fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: payload,
  })
  const json = await response.json()
  console.log(json)
  outputText.value = json.output
  spinnerVisible.value = false
}
</script>

<template>
  <div id="input-grid" class="uk-grid uk-grid-collapse" uk-grid>
    <div class="uk-width-expand">
      <textarea
        id="input-textarea"
        class="uk-textarea"
        v-model="inputText"
        :style="{ height: inputTextareaHeight + 'px' }"
        @keyup.shift.enter="submit"
      ></textarea>
    </div>
    <div class="play-button">
      <a class="uk-icon-button uk-button-primary" uk-icon="play" @click="submit"></a>
    </div>
    <div><div v-if="spinnerVisible" uk-spinner></div></div>
  </div>
  <div class="uk-margin" uk-margin>
    <textarea
      ref="outputTextarea"
      class="uk-textarea"
      v-model="outputText"
      :style="{ height: outputTextareaHeight + 'px' }"
      disabled
    ></textarea>
  </div>
</template>

<style scoped>
#input-grid {
  position: relative;
}
textarea {
  overflow: hidden;
  box-sizing: border-box;
  min-height: 60px;
  height: 60px;
  resize: none;
}

.play-button {
  position: absolute;
  bottom: 10px;
  right: 10px;
}
.play-button a svg {
  color: white;
}
</style>
