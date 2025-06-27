<script setup lang="ts">
import { ref, watch, onBeforeMount } from 'vue'
// const openReadmeInEditor = () => fetch('/__open-in-editor?file=README.md')
const props = defineProps<{
  server?: string
}>()

// const configuration = ref({
//   models = [],
//   "tokenizers": Tokenizer.available(),
//   "datasets": Dataset.available(),
//   "configurations": {
//       "models": Model.available(),
//       "tokenizers": Tokenizer.available(),
//   },
//   "generation_options": Decoder.available()
// });

async function updateConfiguration() {
  console.log("updateConfiguration");
  if (!props.server) {
    console.error("Server URL is not defined.");
    return;
  }
  const url = new URL("/config", props.server);
  const response = await fetch(url, {
    method: "GET",
  });
  const json = await response.json();
  console.log(json);
};

onBeforeMount(() => {
  updateConfiguration();
});

watch(props, async (newProps, oldProps) => {
  if (newProps.server != oldProps.server) {
    updateConfiguration();
  }
});

// TODO: on create, load the configuration from the server
</script>

<template>
  <h1>
    Configuration View
  </h1>
</template>
