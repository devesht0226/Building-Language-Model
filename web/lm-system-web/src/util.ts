import type { Parameter } from "./configurationTypes";

export function available(
  container: string[], 
  selected: string,
  value: string, 
  ): string {
  if (selected === value) {
    return 'selected';
  }
  else if (container.includes(value)) {
    return 'available';
  }
  return 'unavailable';
}

export function formatTooltip(source: string) {
  // TODO: Good styling for tooltip
  const text = source.replace(/\n/g, ' ');
  return 'title: ' + text + ' pos: bottom-left; delay: 500'
}

export function getStepSize(parameter: Parameter): number {
  var step: number = (parameter.max-parameter.min)/20
  if (parameter.dtype == "INT"){
    step = parseInt(`${step}`, 10)
  }
  return step
}