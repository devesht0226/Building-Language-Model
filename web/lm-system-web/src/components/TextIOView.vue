<script setup lang="ts">
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import type { Parameter } from '../configurationTypes'
import { server } from '../settings'

const props = defineProps<{
  parameters: Parameter[]
  selectedConfiguration: string
  selectedStrategy: string
}>()

const spinnerVisible = ref(false)
const isGenerating = ref(false)
const inputText = ref('It was a bright cold day in April, and the clocks were striking thirteen.')
const outputText = ref('')
let socket: WebSocket | null = null

const inputTextareaHeight = computed(() => {
  // 82 is the max for the last line to not have clipping. 100 for all following
  var lines: number = Math.floor((inputText.value.length - 178) / 200) + 1
  return lines * 23 + 25
})

const outputTextareaHeight = computed(() => {
  // 82 is the max for the last line to not have clipping. 100 for all following
  var lines: number = Math.floor((inputText.value.length - 178) / 200) + 1
  return lines * 23 + 25
})

// Create WebSocket connection
function createWebSocket() {
  const wsUrl = server ? server.replace(/^http/, 'ws') + '/ws/generate' : null
  if (!wsUrl) {
    console.error('Server URL is not defined.')
    return null
  }
  
  const ws = new WebSocket(wsUrl)
  
  ws.onopen = () => {
    console.log('WebSocket connection established')
  }
  
  ws.onmessage = (event) => {
    const data = JSON.parse(event.data)
    
    if (data.token) {
      // Append the new token to the output
      outputText.value += data.token
      
      // Auto-scroll the output textarea to the bottom
      const textarea = document.querySelector('textarea[v-model="outputText"]')
      if (textarea) {
        setTimeout(() => {
          textarea.scrollTop = textarea.scrollHeight
        }, 0)
      }
    } else if (data.done) {
      // Generation is complete
      isGenerating.value = false
      spinnerVisible.value = false
    } else if (data.error) {
      // Handle error
      outputText.value = 'Error: ' + data.error
      isGenerating.value = false
      spinnerVisible.value = false
    }
  }
  
  ws.onclose = () => {
    console.log('WebSocket connection closed')
    socket = null
  }
  
  ws.onerror = (error) => {
    console.error('WebSocket error:', error)
    isGenerating.value = false
    spinnerVisible.value = false
  }
  
  return ws
}

// Clean up WebSocket on component unmount
onBeforeUnmount(() => {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.close()
  }
})

async function submit() {
  // Clear previous output
  outputText.value = ''
  spinnerVisible.value = true
  isGenerating.value = true
  
  // Close any existing WebSocket connection
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.close()
    socket = null
  }
  
  try {
    // Try WebSocket first (for token-by-token generation)
    if (await useWebSocket()) {
      // WebSocket generation handled in useWebSocket()
    } else {
      // Fallback to regular API if WebSocket fails
      await useFetchAPI()
    }
  } catch (error: any) {
    outputText.value = 'Error: ' + error.message
    spinnerVisible.value = false
    isGenerating.value = false
  }
}

async function useWebSocket(): Promise<boolean> {
  if (!server) {
    console.error('Server URL is not defined.')
    return false
  }
  
  // Create WebSocket if it doesn't exist or is closed
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    socket = createWebSocket()
    
    // Wait for connection to establish
    if (socket) {
      try {
        await new Promise<void>((resolve, reject) => {
          if (!socket) {
            reject(new Error('No socket available'))
            return
          }
          
          if (socket.readyState === WebSocket.OPEN) {
            resolve()
          } else {
            socket.onopen = () => resolve()
            socket.onerror = (e) => reject(e)
            
            // Timeout if connection takes too long
            setTimeout(() => reject(new Error('WebSocket connection timeout')), 5000)
          }
        })
      } catch (error) {
        console.error('Failed to establish WebSocket connection:', error)
        return false
      }
    }
  }
  
  if (socket && socket.readyState === WebSocket.OPEN) {
    const param = props.parameters.map((param) => [param.name, param.value])
    param.push(['strategy', props.selectedStrategy])
    
    const message = {
      prompt: inputText.value,
      trained_model_name: props.selectedConfiguration,
      generation_config: Object.fromEntries(param)
    }
    
    socket.send(JSON.stringify(message))
    return true
  }
  
  return false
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
