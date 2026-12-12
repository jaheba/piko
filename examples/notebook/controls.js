import { ExternalModule } from '@pydantic/monty/wasm'

// Keep values local to the cell that requested them. Monty imports the module
// once per session, so each execution starts a fresh list of controls.
export function createControls() {
  let inputs
  let fields
  let metrics

  function field(label, spec, valid) {
    if (typeof label !== 'string' || !label || fields.some((item) => item.label === label)) {
      throw new TypeError('Controls need distinct, nonempty labels')
    }
    const input = inputs.get(label)
    const value = valid(input) ? input : spec.initial
    fields.push({ label, ...spec, value })
    return value
  }

  return {
    module: new ExternalModule({
      select(label, options) {
        if (!Array.isArray(options) || !options.length || !options.every((item) => typeof item === 'string')) {
          throw new TypeError('Expected a nonempty list of strings')
        }
        return field(label, { options, initial: options[0] }, (value) => options.includes(value))
      },
      slider(label, min, max, initial, step = 1) {
        const valid = (value) => Number.isSafeInteger(value) && value >= min && value <= max && (value - min) % step === 0
        if (![min, max, step].every(Number.isSafeInteger) || min >= max || step <= 0 || !valid(initial)) {
          throw new TypeError('Expected integer bounds, a positive step and an initial value on the slider')
        }
        return field(label, { min, max, initial, step }, valid)
      },
      metric(label, value) {
        if (typeof label !== 'string' || !['string', 'number', 'bigint'].includes(typeof value)) {
          throw new TypeError('Expected a metric label and a number or string')
        }
        metrics.push({ label, value })
      },
    }),
    start(values) {
      inputs = values
      fields = []
      metrics = []
      return { fields, metrics }
    },
  }
}

export function renderControls({ fields, metrics }, change) {
  const panel = document.createElement('div')
  panel.className = 'cell-panel'
  if (fields.length) {
    const group = document.createElement('div')
    group.className = 'field-row'
    const values = new Map(fields.map(({ label, value }) => [label, value]))
    for (const field of fields) {
      const label = document.createElement('label')
      label.textContent = field.label
      const input = document.createElement(field.options ? 'select' : 'input')
      input.setAttribute('aria-label', field.label)
      if (field.options) {
        for (const option of field.options) input.add(new Option(option, option))
        input.value = field.value
      } else {
        const { min, max, step, value } = field
        Object.assign(input, { type: 'range', min, max, step, value })
        const current = document.createElement('span')
        current.textContent = value
        input.addEventListener('input', () => { current.textContent = input.value })
        label.append(current)
      }
      input.addEventListener('change', () => {
        values.set(field.label, field.options ? input.value : input.valueAsNumber)
        change(values, input)
      })
      label.append(input)
      group.append(label)
    }
    const reset = document.createElement('button')
    reset.className = 'button secondary'
    reset.textContent = 'Reset'
    reset.addEventListener('click', () => change(new Map(), reset))
    group.append(reset)
    panel.append(group)
  }
  if (metrics.length) {
    const summary = document.createElement('dl')
    summary.className = 'metric-row'
    for (const { label, value } of metrics) {
      const pair = document.createElement('div')
      const term = document.createElement('dt')
      term.textContent = label
      const result = document.createElement('dd')
      result.textContent = value
      pair.append(term, result)
      summary.append(pair)
    }
    panel.append(summary)
  }
  return panel
}
