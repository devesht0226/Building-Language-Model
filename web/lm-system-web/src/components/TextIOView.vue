<script setup lang="ts">
import { ref, computed } from 'vue'
import type {Parameter } from '../configurationTypes';
import { server } from '../settings'

const props = defineProps<{
  parameters: Parameter[],
  selectedConfiguration: string,
  selectedStrategy: string,
}>()

const spinnerVisible = ref(false)

const inputText = ref("It was a bright cold day in April, and the clocks were striking thirteen.");
const outputText = ref("");

const inputTextareaHeight = computed(() => {
  // 82 is the max for the last line to not have clipping. 100 for all following
  var lines: number = Math.floor((inputText.value.length - 178) / 200) + 1
  return (lines * 23) + 25
})

const outputTextareaHeight = computed(() => {
  // 82 is the max for the last line to not have clipping. 100 for all following
  var lines: number = Math.floor((inputText.value.length - 178) / 200) + 1
  return (lines * 23) + 25
})

async function submit() {
  spinnerVisible.value = true
  if (!server) {
    console.error("Server URL is not defined.");
    return;
  }
  try {
    const url = new URL("\generate", server);
    const param = props.parameters.map((param) => [param.name, param.value] )
    param.push(['strategy', props.selectedStrategy])
    const body = {
      "generate": {
        "trained_model_name": props.selectedConfiguration,
        "prompt": inputText.value
        },
        "generation_config": Object.fromEntries(param)
      }
    console.log(body)
    const payload = JSON.stringify(body)
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: payload
    })
    const json = await response.json();
    console.log(json)
    outputText.value = json.output
  } catch (error: any) {
    outputText.value = error
  }
  spinnerVisible.value = false
}

</script>

<template>
  <div id="input-grid" class="uk-grid uk-grid-collapse" uk-grid>
    <div class="uk-width-expand">
      <textarea id="input-textarea" 
        class="uk-textarea" 
        v-model="inputText"
        :style="{ height: inputTextareaHeight + 'px' }"
        @keyup.shift.enter="submit"
        ></textarea>
    </div>
    <div class="play-button">
      <a class="uk-icon-button uk-button-primary" 
        uk-icon="play" 
        @click="submit"></a>
    </div>
    <div><div v-if="spinnerVisible" uk-spinner></div></div>
  </div>
  <div class="uk-margin" uk-margin>
      <textarea class="uk-textarea"
        v-model="outputText"
        :style="{ height: outputTextareaHeight + 'px' }"
        disabled></textarea>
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

.play-button{
  position: absolute;
  bottom: 10px;
  right: 10px;
}
.play-button a svg {
  color: white;
}
</style>
