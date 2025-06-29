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