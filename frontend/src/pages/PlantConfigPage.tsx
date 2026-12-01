import { useEffect, useRef, useState } from "react";
import PlantPicker from "../components/PlantPicker";
import { getPlantConfig, setPlantConfig, getLocations, importPlant, exportPlantInput } from "../api/client";
import type { PlantConfig, DependencyBlock, UncertaintyBlock, ProjectOverview } from "../types";
import UncertaintyEditor, { DISTRIBUTIONS, paramSummary } from "../components/UncertaintyEditor";
import HelpTip from "../components/HelpTip";
import { openJsonFile, saveJsonFile } from "../jsonFiles";
import { nameLabel } from "../format";
import NumberInput from "../components/NumberInput";

// ── Parameter dependencies (3.0 dependency DAG) ────────────────────
// A dependency ties one parameter to others: dependent = Σ weight·parent
// + offset. It lives in the plant config (consumption_dependency /
// production_dependency / dependency blocks) and is honoured by Monte
// Carlo, sensitivity, and tornado alike.

const PROJECT_PARAMS = [
  "fixed_capital_factor", "fixed_opex_factor", "project_lifetime",
  "interest_rate", "plant_utilization", "tax_rate", "operator_hourly_rate",
];

interface DepRule {
  target: string;                              // "consumption:x" | "production:y" | "project:p"
  parents: { ref: string; weight: number }[];
  offset: number;
  noise: number | null;                        // MC-only additive noise on the DAG-implied mean
}

/** One additional CAPEX entry, as edited in the table */
interface CapexRow { name: string; cost: number; year: number }

const refLabel = (ref: string) => {
  const [kind, name] = ref.split(":");
  return `${nameLabel(name)} (${kind})`;
};

const allNodeRefs = (config: PlantConfig): string[] => [
  ...Object.keys(config.variable_opex_inputs).map((k) => `consumption:${k}`),
  ...Object.keys(config.plant_products).map((k) => `production:${k}`),
  ...PROJECT_PARAMS.map((p) => `project:${p}`),
];

const rulesFromConfig = (config: PlantConfig): DepRule[] => {
  const rules: DepRule[] = [];
  const push = (target: string, block: DependencyBlock | null | undefined, noise: number | null) => {
    if (!block || !block.depends_on) return;
    rules.push({
      target,
      parents: Object.entries(block.depends_on).map(([ref, weight]) => ({ ref, weight })),
      offset: block.offset ?? 0,
      noise,
    });
  };
  for (const [k, v] of Object.entries(config.variable_opex_inputs)) {
    push(`consumption:${k}`, v.consumption_dependency, v.consumption_uncertainty?.noise ?? null);
  }
  for (const [k, v] of Object.entries(config.plant_products)) {
    push(`production:${k}`, v.production_dependency, v.production_uncertainty?.noise ?? null);
  }
  push("project:operator_hourly_rate", config.operator_hourly_rate.dependency,
    config.operator_hourly_rate.noise ?? null);
  for (const [p, v] of Object.entries(config.project_uncertainties ?? {})) {
    if (p === "operator_hourly_rate") continue;
    push(`project:${p}`, v.dependency as DependencyBlock | null, (v.noise as number | undefined) ?? null);
  }
  return rules;
};

// Remove the dependency (and its noise) stored at `target`, restoring the
// shape an independent parameter needs.
const clearDep = (config: PlantConfig, target: string): PlantConfig => {
  const [kind, name] = target.split(":");
  const next = structuredClone(config);
  if (kind === "consumption" && next.variable_opex_inputs[name]) {
    delete next.variable_opex_inputs[name].consumption_dependency;
    delete next.variable_opex_inputs[name].consumption_uncertainty;
  } else if (kind === "production" && next.plant_products[name]) {
    delete next.plant_products[name].production_dependency;
    delete next.plant_products[name].production_uncertainty;
  } else if (target === "project:operator_hourly_rate") {
    delete next.operator_hourly_rate.dependency;
    delete next.operator_hourly_rate.noise;
    // A dependent op-rate must not carry std; give it back on release
    if (next.operator_hourly_rate.std == null) next.operator_hourly_rate.std = 0;
  } else if (kind === "project") {
    const pu = next.project_uncertainties ?? {};
    if (pu[name]) {
      delete pu[name].dependency;
      delete pu[name].noise;
      if (Object.keys(pu[name]).length === 0) delete pu[name];
    }
    next.project_uncertainties = Object.keys(pu).length ? pu : null;
  }
  return next;
};

// Write `rule` into the config (clearing whatever was at `prevTarget` first
// when the dependent changed).
const writeDep = (config: PlantConfig, prevTarget: string | null, rule: DepRule): PlantConfig => {
  let next = prevTarget && prevTarget !== rule.target ? clearDep(config, prevTarget) : structuredClone(config);
  next = prevTarget === rule.target ? clearDep(next, rule.target) : next;
  const block: DependencyBlock = {
    depends_on: Object.fromEntries(rule.parents.map((p) => [p.ref, p.weight])),
    offset: rule.offset,
  };
  const [kind, name] = rule.target.split(":");
  if (kind === "consumption" && next.variable_opex_inputs[name]) {
    next.variable_opex_inputs[name].consumption_dependency = block;
    if (rule.noise != null) next.variable_opex_inputs[name].consumption_uncertainty = { noise: rule.noise };
  } else if (kind === "production" && next.plant_products[name]) {
    next.plant_products[name].production_dependency = block;
    if (rule.noise != null) next.plant_products[name].production_uncertainty = { noise: rule.noise };
  } else if (rule.target === "project:operator_hourly_rate") {
    next.operator_hourly_rate.dependency = block;
    // A dependent's value is set by the graph: the library rejects "std"
    // (only zero-centered "noise" applies), and absolute min/max bounds
    // would truncate that noise distribution to nothing — drop them all,
    // including a nested rate_uncertainty block from the distribution
    // editor (the library prefers that block and would reject its std).
    delete next.operator_hourly_rate.std;
    delete next.operator_hourly_rate.min;
    delete next.operator_hourly_rate.max;
    delete next.operator_hourly_rate.rate_uncertainty;
    if (rule.noise != null) next.operator_hourly_rate.noise = rule.noise;
  } else if (kind === "project") {
    const pu = next.project_uncertainties ?? {};
    // Replace, don't merge: leftover std/min/max from an independent
    // uncertainty block would clash with dependent-noise semantics
    pu[name] = { dependency: block };
    if (rule.noise != null) pu[name].noise = rule.noise;
    next.project_uncertainties = pu;
  }
  return next;
};

const defaultConfig: PlantConfig = {
  plant_name: "My Plant", process_type: "Fluids", country: "United States",
  region: "Gulf Coast", currency: "USD", exchange_rate: 1.0,
  interest_rate: 0.09, project_lifetime: 20, plant_utilization: 1.0,
  tax_rate: 0.0, working_capital: null, depreciation: null,
  operators_per_shift: null, operators_hired: null,
  operator_hourly_rate: { rate: 38.11, std: 10, min: 10, max: 100 },
  working_weeks_per_year: 49, working_shifts_per_week: 5,
  operating_shifts_per_day: 3, variable_opex_inputs: {},
  plant_products: {}, fc: null, fp: null,
  additional_capex_years: null, additional_capex_cost: null,
};

interface Props {
  setError: (e: string | null) => void;
  setNotice: (m: string | null) => void;
  markDirty: () => void;
  /** Plants of the project, for the plant picker (null while loading). */
  project: ProjectOverview | null;
  onSwitchPlant: (id: string) => Promise<void>;
  onAddPlant: () => Promise<void>;
}

export default function PlantConfigPage({ setError, setNotice, markDirty, project, onSwitchPlant, onAddPlant }: Props) {
  const [config, setConfig] = useState<PlantConfig>({ ...defaultConfig });
  // Config as last loaded from / saved to the backend — the form has
  // unsaved edits whenever it differs.
  const savedJson = useRef(JSON.stringify(defaultConfig));
  const [switching, setSwitching] = useState(false);
  const [locations, setLocations] = useState<Record<string, unknown>>({});
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    getPlantConfig().then((c) => {
      if (c && Object.keys(c).length > 0) {
        setConfig(c as PlantConfig);
        savedJson.current = JSON.stringify(c);
      }
    }).catch((e: unknown) => {
      setError(e instanceof Error ? e.message : "Failed to load plant config");
    });
    getLocations().then(setLocations).catch((e: unknown) => {
      setError(e instanceof Error ? e.message : "Failed to load locations");
    });
  }, []);

  const regions = (() => {
    const loc = locations[config.country];
    if (!loc) return [];
    if (typeof loc === "number") return [];
    return Object.keys(loc as Record<string, number>);
  })();

  const [saveError, setSaveError] = useState<string | null>(null);
  const [editingVarOpexKey, setEditingVarOpexKey] = useState<string | null>(null);
  const [editingVarOpexName, setEditingVarOpexName] = useState("");
  const [editingProductKey, setEditingProductKey] = useState<string | null>(null);
  const [editingProductName, setEditingProductName] = useState("");

  const save = async () => {
    setSaveError(null);
    try {
      await setPlantConfig(config);
      savedJson.current = JSON.stringify(config);
      markDirty();
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
    } catch (e: unknown) {
      setSaveError(e instanceof Error ? e.message : "Save failed");
    }
  };

  /** Switch plant / add one, saving this form's unsaved edits first so
      they aren't lost when the page reloads for the other plant. */
  const leavePlant = async (go: () => Promise<void>) => {
    setError(null);
    setSwitching(true);
    try {
      if (JSON.stringify(config) !== savedJson.current) {
        await setPlantConfig(config);
        savedJson.current = JSON.stringify(config);
        markDirty();
      }
      await go();
    } catch (e: unknown) {
      setError(`Couldn't save this plant before switching: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setSwitching(false);
    }
  };

  // A plant file waiting for the user to confirm replacing this plant's settings
  const [pendingImport, setPendingImport] = useState<{ name: string; data: unknown } | null>(null);

  const startImport = async () => {
    setError(null);
    try {
      const file = await openJsonFile("Import plant input JSON");
      if (file) setPendingImport(file);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Import failed");
    }
  };

  const doImport = async () => {
    if (!pendingImport) return;
    const { name, data } = pendingImport;
    setPendingImport(null);
    try {
      const r = await importPlant(data);
      setConfig(r.config);
      savedJson.current = JSON.stringify(r.config);
      markDirty();
      setNotice([`Imported the plant settings from ${name}.`, ...r.notes].join(" "));
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Import failed");
    }
  };

  const exportInput = async () => {
    setError(null);
    try {
      // The file is written from the saved configuration: save edits first
      if (JSON.stringify(config) !== savedJson.current) {
        await setPlantConfig(config);
        savedJson.current = JSON.stringify(config);
        markDirty();
      }
      const f = await exportPlantInput();
      const where = await saveJsonFile(f.name, f.content, "Save plant input JSON");
      if (where) setNotice(`Saved ${where}`);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Save failed");
    }
  };

  const u = (field: keyof PlantConfig, value: unknown) =>
    setConfig((prev) => ({ ...prev, [field]: value }));

  // Depreciation: only keys the user sets are stored; blank removes the key
  // so the package default applies (an empty dict goes back to null).
  const dep = (config.depreciation ?? {}) as Record<string, unknown>;
  const depMethod = (dep.method as string) ?? "straight_line";
  const setDep = (key: string, value: unknown) =>
    setConfig((prev) => {
      const d: Record<string, unknown> = { ...(prev.depreciation ?? {}) };
      if (value === null || value === "") delete d[key];
      else d[key] = value;
      return { ...prev, depreciation: Object.keys(d).length ? d : null };
    });
  const depNum = (key: string) => (e: React.ChangeEvent<HTMLInputElement>) =>
    setDep(key, e.target.value === "" ? null : +e.target.value);

  // Additional CAPEX rows from either library form; an older unnamed list
  // gets "Additional CAPEX n" names, and every edit saves the named form
  // ({name: cost} / {name: year}). None left = no additional CAPEX.
  const capexRows = (c: PlantConfig): CapexRow[] => {
    const cost = c.additional_capex_cost ?? [];
    const years = c.additional_capex_years;
    const entries = Array.isArray(cost)
      ? cost.map((v, i): [string, number] => [`Additional CAPEX ${i + 1}`, v])
      : Object.entries(cost);
    return entries.map(([name, v], i) => ({
      name, cost: v,
      year: (Array.isArray(years) ? years[i] : Array.isArray(cost) ? undefined : years?.[name]) ?? 1,
    }));
  };
  const capex = capexRows(config);
  const setCapexRows = (rows: CapexRow[]) =>
    setConfig((prev) => ({
      ...prev,
      additional_capex_cost: rows.length ? Object.fromEntries(rows.map((r) => [r.name, r.cost])) : null,
      additional_capex_years: rows.length ? Object.fromEntries(rows.map((r) => [r.name, r.year])) : null,
    }));

  // Variable OPEX helpers
  const addVarOpex = () => {
    const name = prompt("Variable OPEX item name (e.g., electricity):");
    if (!name) return;
    setConfig((prev) => ({
      ...prev,
      variable_opex_inputs: { ...prev.variable_opex_inputs, [name]: { consumption: 0, price: 0, std: 0, min: 0, max: 99999 } },
    }));
  };

  const removeVarOpex = (key: string) => {
    setConfig((prev) => {
      const copy = { ...prev.variable_opex_inputs };
      delete copy[key];
      return { ...prev, variable_opex_inputs: copy };
    });
  };

  const renameVarOpex = (oldKey: string, newKey: string) => {
    const trimmed = newKey.trim();
    // A name already in use would overwrite that item: keep the old name
    if (!trimmed || trimmed === oldKey || trimmed in config.variable_opex_inputs) { setEditingVarOpexKey(null); return; }
    setConfig((prev) => {
      const renamed = Object.fromEntries(
        Object.entries(prev.variable_opex_inputs).map(([k, v]) => (k === oldKey ? [trimmed, v] : [k, v]))
      );
      return { ...prev, variable_opex_inputs: renamed };
    });
    setEditingVarOpexKey(null);
  };

  const updateVarOpex = (key: string, field: string, value: number) => {
    setConfig((prev) => ({
      ...prev,
      variable_opex_inputs: {
        ...prev.variable_opex_inputs,
        [key]: { ...prev.variable_opex_inputs[key], [field]: value },
      },
    }));
  };

  // Products helpers
  const addProduct = () => {
    const name = prompt("Product name (e.g., hydrogen):");
    if (!name) return;
    setConfig((prev) => ({
      ...prev,
      plant_products: { ...prev.plant_products, [name]: { production: 0, price: 0, std: 0, min: 0, max: 99999 } },
    }));
  };

  const removeProduct = (key: string) => {
    setConfig((prev) => {
      const copy = { ...prev.plant_products };
      delete copy[key];
      return { ...prev, plant_products: copy };
    });
  };

  const renameProduct = (oldKey: string, newKey: string) => {
    const trimmed = newKey.trim();
    if (!trimmed || trimmed === oldKey || trimmed in config.plant_products) { setEditingProductKey(null); return; }
    setConfig((prev) => {
      const renamed = Object.fromEntries(
        Object.entries(prev.plant_products).map(([k, v]) => (k === oldKey ? [trimmed, v] : [k, v]))
      );
      return { ...prev, plant_products: renamed };
    });
    setEditingProductKey(null);
  };

  const updateProduct = (key: string, field: string, value: number) => {
    setConfig((prev) => ({
      ...prev,
      plant_products: {
        ...prev.plant_products,
        [key]: { ...prev.plant_products[key], [field]: value },
      },
    }));
  };

  // ── Uncertainty editor plumbing ─────────────────────────────────────
  // Every uncertainty (price, quantity, operator rate) is a distribution
  // block the library's _resolve_dist_params reads: dist_id + the fields
  // that family needs. The editor modal manages one block at a time.
  type UEdit =
    | { kind: "price" | "quantity"; root: "variable_opex_inputs" | "plant_products"; key: string; distId?: number }
    | { kind: "rate"; distId?: number };
  const [uEdit, setUEdit] = useState<UEdit | null>(null);

  // Legacy shapes (item-level std/min/max for prices, operator_hourly_rate's
  // own std/min/max) are read as a Normal block so old configs prefill.
  const legacyNormal = (o: { std?: number; min?: number; max?: number }): UncertaintyBlock | null =>
    (o.std ?? 0) > 0 ? { dist_id: 3, std: o.std, min: o.min, max: o.max } : null;

  const uEditValue = (e: UEdit): UncertaintyBlock | null => {
    if (e.kind === "rate") {
      return config.operator_hourly_rate.rate_uncertainty ?? legacyNormal(config.operator_hourly_rate);
    }
    const item = config[e.root][e.key];
    if (e.kind === "price") return item.price_uncertainty ?? legacyNormal(item);
    return (e.root === "variable_opex_inputs" ? item.consumption_uncertainty : item.production_uncertainty) ?? null;
  };

  const uEditTitle = (e: UEdit): string => {
    if (e.kind === "rate") return "Operator hourly rate uncertainty";
    const what = e.kind === "price" ? "price" : e.root === "variable_opex_inputs" ? "consumption" : "production";
    return `${e.key} ${what} uncertainty`;
  };

  const uEditSave = (e: UEdit, block: UncertaintyBlock | null) => {
    // Compute the next config synchronously so it can be both applied to
    // local state and pushed to the backend in one go — uncertainty edits
    // auto-save on Apply/None, no separate "Save Configuration" needed.
    const next = structuredClone(config);
    if (e.kind === "rate") {
      // Preferred nested block; drop the legacy top-level shape so the
      // library doesn't fall back to it
      if (block) next.operator_hourly_rate.rate_uncertainty = block;
      else delete next.operator_hourly_rate.rate_uncertainty;
      delete next.operator_hourly_rate.std;
      delete next.operator_hourly_rate.min;
      delete next.operator_hourly_rate.max;
    } else {
      const item = next[e.root][e.key];
      if (e.kind === "price") {
        if (block) item.price_uncertainty = block;
        else delete item.price_uncertainty;
        delete item.std;
        delete item.min;
        delete item.max;
      } else {
        const uKey = e.root === "variable_opex_inputs" ? "consumption_uncertainty" : "production_uncertainty";
        if (block) item[uKey] = block;
        else delete item[uKey];
      }
    }
    setConfig(next);
    setUEdit(null);
    // Fire-and-forget persist; errors surface next to the Save button
    setSaveError(null);
    setPlantConfig(next)
      .then(() => {
        savedJson.current = JSON.stringify(next);
        markDirty();
        setSaved(true);
        setTimeout(() => setSaved(false), 2000);
      })
      .catch((err: unknown) => {
        setSaveError(err instanceof Error ? err.message : "Auto-save failed — press Save Configuration");
      });
  };

  // Dropdown-first picker: the distribution family is chosen right in the
  // cell; picking one opens the parameter popup for that family, and the
  // chip next to it reopens the popup to tweak values. "None" clears the
  // block immediately. Cancelling the popup leaves the config untouched,
  // so the (controlled) dropdown snaps back on its own.
  const uncertaintyPicker = (target: UEdit, block: UncertaintyBlock | null) => (
    <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
      <select
        value={block ? String(block.dist_id ?? 3) : ""}
        onChange={(ev) => {
          const v = ev.target.value;
          if (v === "") uEditSave(target, null);
          else setUEdit({ ...target, distId: +v });
        }}
        style={{ fontSize: 12, padding: "4px 6px", maxWidth: 140 }}
      >
        <option value="">None</option>
        {DISTRIBUTIONS.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
      </select>
      {block && (
        <button
          className="btn-secondary" style={{ padding: "3px 8px", fontSize: 12 }}
          title="Edit distribution parameters"
          onClick={() => setUEdit({ ...target, distId: block.dist_id ?? 3 })}
        >
          {paramSummary(block)} ✎
        </button>
      )}
    </div>
  );

  // Dependency rules are derived from the config on every render; edits
  // write straight back into the config via writeDep/clearDep.
  const rules = rulesFromConfig(config);
  const nodeRefs = allNodeRefs(config);
  const availableTargets = (current: string | null) =>
    nodeRefs.filter((r) => r === current || !rules.some((rl) => rl.target === r));
  // Parameters a rule's parent row can pick: not the dependent, and not a
  // parent on another row (depends_on is keyed by parent, so a repeat would
  // merge the two rows)
  const parentChoices = (rule: DepRule, row: number | null) =>
    nodeRefs.filter((r) => r !== rule.target && !rule.parents.some((q, qi) => qi !== row && q.ref === r));

  return (
    <div>
      <PlantPicker
        project={project}
        disabled={switching}
        // the open plant shows its name as currently typed
        activeLabel={config.plant_name}
        onSwitch={(id) => leavePlant(() => onSwitchPlant(id))}
        onAdd={() => leavePlant(onAddPlant)}
        hint="unsaved changes are saved when you switch"
      />

      {/* General */}
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap", marginBottom: 16 }}>
          <h2 style={{ margin: 0 }}>General</h2>
          <div className="json-actions">
            <button className="btn-secondary" onClick={startImport} title="Read a plant input file (the format openpytea.io.load_plant_config reads)">Import JSON…</button>
            <button className="btn-secondary" onClick={exportInput} title="Write this plant's settings as a file load_plant_config reads back">Save input JSON…</button>
          </div>
        </div>
        <div className="form-grid">
          <div className="form-group">
            <label>Plant Name<HelpTip id="plant.plant_name" /></label>
            <input value={config.plant_name} onChange={(e) => u("plant_name", e.target.value)} />
          </div>
          <div className="form-group">
            <label>Process Type<HelpTip id="plant.process_type" /></label>
            <select value={config.process_type} onChange={(e) => u("process_type", e.target.value)}>
              <option>Solids</option><option>Fluids</option><option>Mixed</option>
            </select>
          </div>
          <div className="form-group">
            <label>Country<HelpTip id="plant.country" /></label>
            <select value={config.country} onChange={(e) => {
              const loc = locations[e.target.value];
              u("country", e.target.value);
              u("region", loc && typeof loc === "object" ? Object.keys(loc)[0] : "");
            }}>
              {Object.keys(locations).map((c) => <option key={c}>{c}</option>)}
            </select>
          </div>
          {regions.length > 0 && (
            <div className="form-group">
              <label>Region<HelpTip id="plant.region" /></label>
              <select value={config.region} onChange={(e) => u("region", e.target.value)}>
                {regions.map((r) => <option key={r}>{r}</option>)}
              </select>
            </div>
          )}
          <div className="form-group">
            <label>Currency<HelpTip id="plant.currency" /></label>
            <input value={config.currency} onChange={(e) => u("currency", e.target.value)} />
          </div>
          <div className="form-group">
            <label>Exchange Rate<HelpTip id="plant.exchange_rate" /></label>
            <input type="number" step="0.01" value={config.exchange_rate} onChange={(e) => u("exchange_rate", +e.target.value)} />
          </div>
        </div>
      </div>

      {/* Financial */}
      <div className="card">
        <h2>Financial Parameters</h2>
        <div className="form-grid">
          <div className="form-group">
            <label>Interest Rate<HelpTip id="plant.interest_rate" /></label>
            <input type="number" step="0.01" value={config.interest_rate} onChange={(e) => u("interest_rate", +e.target.value)} />
          </div>
          <div className="form-group">
            <label>Project Lifetime (years)<HelpTip id="plant.project_lifetime" /></label>
            <input type="number" value={config.project_lifetime} onChange={(e) => u("project_lifetime", +e.target.value)} />
          </div>
          <div className="form-group">
            <label>Plant Utilization (0-1)<HelpTip id="plant.plant_utilization" /></label>
            <input type="number" step="0.01" value={config.plant_utilization} onChange={(e) => u("plant_utilization", +e.target.value)} />
          </div>
          <div className="form-group">
            <label>Tax Rate<HelpTip id="plant.tax_rate" /></label>
            <input type="number" step="0.01" value={config.tax_rate} onChange={(e) => u("tax_rate", +e.target.value)} />
          </div>
          <div className="form-group">
            <label>Working Capital (blank=auto)<HelpTip id="plant.working_capital" /></label>
            <input type="number" value={config.working_capital ?? ""} onChange={(e) => u("working_capital", e.target.value ? +e.target.value : null)} />
          </div>
        </div>
      </div>

      {/* Depreciation */}
      <div className="card">
        <h2>Depreciation<HelpTip id="plant.depreciation" /></h2>
        <div className="form-grid">
          <div className="form-group">
            <label>Method</label>
            <select value={depMethod} onChange={(e) => setDep("method", e.target.value === "straight_line" ? null : e.target.value)}>
              <option value="straight_line">Straight line</option>
              <option value="declining_balance">Declining balance</option>
              <option value="macrs">MACRS (US)</option>
            </select>
          </div>
          {depMethod !== "macrs" && (
            <>
              <div className="form-group">
                <label>Life (years, blank=auto)</label>
                <input type="number" min={1} placeholder={`min(15, lifetime − start)`} value={(dep.life as number) ?? ""} onChange={depNum("life")} />
              </div>
              <div className="form-group">
                <label>Salvage Fraction (0-1)</label>
                <input type="number" step="0.01" min={0} max={1} placeholder="0" value={(dep.salvage_fraction as number) ?? ""} onChange={depNum("salvage_fraction")} />
              </div>
            </>
          )}
          {depMethod === "declining_balance" && (
            <div className="form-group">
              <label>DB Factor (2 = 200% DDB)</label>
              <input type="number" step="0.1" min={0} placeholder="2" value={(dep.db_factor as number) ?? ""} onChange={depNum("db_factor")} />
            </div>
          )}
          {depMethod === "macrs" && (
            <div className="form-group">
              <label>MACRS Class (years)</label>
              <select value={(dep.macrs_class as number) ?? 7} onChange={(e) => setDep("macrs_class", +e.target.value === 7 ? null : +e.target.value)}>
                {[3, 5, 7, 10, 15, 20].map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            </div>
          )}
          <div className="form-group">
            <label>Service Start Year (blank=first production year)</label>
            <input type="number" min={0} step={1} placeholder="auto" value={(dep.service_start_year as number) ?? ""} onChange={depNum("service_start_year")} />
          </div>
        </div>
      </div>

      {/* Labor */}
      <div className="card">
        <h2>Labor & Operations</h2>
        <div className="form-grid">
          <div className="form-group">
            <label>Operator Hourly Rate ($)<HelpTip id="plant.operator_hourly_rate" /></label>
            <input type="number" step="0.01" value={config.operator_hourly_rate.rate}
              onChange={(e) => setConfig((p) => ({ ...p, operator_hourly_rate: { ...p.operator_hourly_rate, rate: +e.target.value } }))} />
          </div>
          <div className="form-group">
            <label>Rate Uncertainty (MC)<HelpTip id="plant.rate_uncertainty" /></label>
            {config.operator_hourly_rate.dependency != null ? (
              <span style={{ fontSize: 12, color: "#868e96", padding: "8px 0" }} title="Set by a parameter dependency — its spread comes from the parents (plus optional noise)">via dependency</span>
            ) : (
              uncertaintyPicker({ kind: "rate" }, config.operator_hourly_rate.rate_uncertainty ?? legacyNormal(config.operator_hourly_rate))
            )}
          </div>
          <div className="form-group">
            <label>Operators/Shift (blank=auto)<HelpTip id="plant.operators_per_shift" /></label>
            <input type="number" value={config.operators_per_shift ?? ""} onChange={(e) => u("operators_per_shift", e.target.value ? +e.target.value : null)} />
          </div>
          <div className="form-group">
            <label>Working Weeks/Year<HelpTip id="plant.working_weeks_per_year" /></label>
            <input type="number" value={config.working_weeks_per_year} onChange={(e) => u("working_weeks_per_year", +e.target.value)} />
          </div>
          <div className="form-group">
            <label>Working Shifts/Week<HelpTip id="plant.working_shifts_per_week" /></label>
            <input type="number" value={config.working_shifts_per_week} onChange={(e) => u("working_shifts_per_week", +e.target.value)} />
          </div>
          <div className="form-group">
            <label>Operating Shifts/Day<HelpTip id="plant.operating_shifts_per_day" /></label>
            <input type="number" value={config.operating_shifts_per_day} onChange={(e) => u("operating_shifts_per_day", +e.target.value)} />
          </div>
        </div>
      </div>

      {/* Additional CAPEX */}
      <div className="card">
        <h2>Additional Capital Cost<HelpTip id="plant.additional_capex" /></h2>
        {capex.length === 0 ? (
          <p style={{ color: "#868e96", fontSize: 13 }}>No additional capital costs. Add one-off investments during the project, such as an equipment replacement.</p>
        ) : (
          <table style={{ width: "auto" }}>
            <thead>
              <tr><th>Name</th><th>Cost ({config.currency || "USD"})</th><th>Year</th><th></th></tr>
            </thead>
            <tbody>
              {capex.map((row, i) => {
                const outside = row.year < 1 || row.year > config.project_lifetime;
                const setRow = (patch: Partial<CapexRow>) => setCapexRows(capex.map((r, j) => (j === i ? { ...r, ...patch } : r)));
                return (
                  <tr key={`${i}:${row.name}`}>
                    <td>
                      {/* Names key the library dicts: committed on blur, and an
                          empty or repeated name goes back to the previous one */}
                      <input
                        type="text" defaultValue={row.name} style={{ width: 200 }}
                        title="A unique name, shown in the capital cost breakdown"
                        onBlur={(e) => {
                          const name = e.target.value.trim();
                          if (!name || capex.some((r, j) => j !== i && r.name === name)) e.target.value = row.name;
                          else if (name !== row.name) setRow({ name });
                        }}
                        onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }}
                      />
                    </td>
                    <td><NumberInput value={row.cost} onChange={(v) => setRow({ cost: v })} style={{ width: 140 }} /></td>
                    <td>
                      <input
                        type="number" min={1} max={config.project_lifetime} step={1} value={row.year}
                        onChange={(e) => setRow({ year: Math.round(+e.target.value) })}
                        title={outside ? `Outside the project lifetime (1–${config.project_lifetime}), so it is ignored` : undefined}
                        style={{ width: 70, borderColor: outside ? "var(--error-text)" : undefined }}
                      />
                    </td>
                    <td><button className="btn-danger" onClick={() => setCapexRows(capex.filter((_, j) => j !== i))}>Remove</button></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
        <button
          className="btn-primary" style={{ marginTop: 12 }}
          onClick={() => {
            let n = capex.length + 1;
            while (capex.some((r) => r.name === `Additional CAPEX ${n}`)) n++;
            setCapexRows([...capex, { name: `Additional CAPEX ${n}`, cost: 0, year: config.project_lifetime }]);
          }}
        >
          + Add Cost
        </button>
      </div>

      {/* Products */}
      <div className="card">
        <h2>Plant Products<HelpTip id="plant.plant_products" /></h2>
        {Object.keys(config.plant_products).length === 0 ? (
          <p style={{ color: "#868e96", fontSize: 13 }}>No products defined. First product is the main product.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Product</th><th>Production (daily)</th><th>Price ($/unit)</th>
                <th>Price uncertainty (MC)<HelpTip id="plant.price_uncertainty" /></th><th>Production uncertainty (MC)<HelpTip id="plant.quantity_uncertainty" /></th><th></th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(config.plant_products).map(([key, val]) => (
                <tr key={key}>
                  <td>
                    {editingProductKey === key ? (
                      <input
                        value={editingProductName}
                        onChange={(e) => setEditingProductName(e.target.value)}
                        onBlur={() => renameProduct(key, editingProductName)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                          if (e.key === "Escape") setEditingProductKey(null);
                        }}
                        autoFocus
                        style={{ width: 130 }}
                      />
                    ) : (
                      <button className="value-edit" style={{ fontWeight: 700 }} title="Click to rename" onClick={() => { setEditingProductKey(key); setEditingProductName(key); }}>{nameLabel(key)}</button>
                    )}
                  </td>
                  <td><NumberInput value={val.production ?? 0} onChange={(v) => updateProduct(key, "production", v)} style={{ width: 100 }} /></td>
                  <td><NumberInput value={val.price ?? 0} onChange={(v) => updateProduct(key, "price", v)} style={{ width: 80 }} /></td>
                  <td>
                    {uncertaintyPicker({ kind: "price", root: "plant_products", key }, val.price_uncertainty ?? legacyNormal(val))}
                  </td>
                  <td>
                    {val.production_dependency ? (
                      <span style={{ fontSize: 12, color: "#868e96" }} title="Set by a parameter dependency — noise is configured in the Dependencies card">via dependency</span>
                    ) : (
                      uncertaintyPicker({ kind: "quantity", root: "plant_products", key }, val.production_uncertainty ?? null)
                    )}
                  </td>
                  <td>
                    <button className="btn-danger" onClick={() => removeProduct(key)}>Remove</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <button className="btn-primary" style={{ marginTop: 12 }} onClick={addProduct}>+ Add Product</button>
      </div>

      {/* Variable OPEX */}
      <div className="card">
        <h2>Variable OPEX Inputs<HelpTip id="plant.variable_opex_inputs" /></h2>
        {Object.keys(config.variable_opex_inputs).length === 0 ? (
          <p style={{ color: "#868e96", fontSize: 13 }}>No variable costs defined yet.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Item</th><th>Consumption (daily)</th><th>Price ($/unit)</th>
                <th>Price uncertainty (MC)<HelpTip id="plant.price_uncertainty" /></th><th>Consumption uncertainty (MC)<HelpTip id="plant.quantity_uncertainty" /></th><th></th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(config.variable_opex_inputs).map(([key, val]) => (
                <tr key={key}>
                  <td>
                    {editingVarOpexKey === key ? (
                      <input
                        value={editingVarOpexName}
                        onChange={(e) => setEditingVarOpexName(e.target.value)}
                        onBlur={() => renameVarOpex(key, editingVarOpexName)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                          if (e.key === "Escape") setEditingVarOpexKey(null);
                        }}
                        autoFocus
                        style={{ width: 130 }}
                      />
                    ) : (
                      <button className="value-edit" style={{ fontWeight: 700 }} title="Click to rename" onClick={() => { setEditingVarOpexKey(key); setEditingVarOpexName(key); }}>{nameLabel(key)}</button>
                    )}
                  </td>
                  <td><NumberInput value={val.consumption ?? 0} onChange={(v) => updateVarOpex(key, "consumption", v)} style={{ width: 100 }} /></td>
                  <td><NumberInput value={val.price ?? 0} onChange={(v) => updateVarOpex(key, "price", v)} style={{ width: 80 }} /></td>
                  <td>
                    {uncertaintyPicker({ kind: "price", root: "variable_opex_inputs", key }, val.price_uncertainty ?? legacyNormal(val))}
                  </td>
                  <td>
                    {val.consumption_dependency ? (
                      <span style={{ fontSize: 12, color: "#868e96" }} title="Set by a parameter dependency — noise is configured in the Dependencies card">via dependency</span>
                    ) : (
                      uncertaintyPicker({ kind: "quantity", root: "variable_opex_inputs", key }, val.consumption_uncertainty ?? null)
                    )}
                  </td>
                  <td>
                    <button className="btn-danger" onClick={() => removeVarOpex(key)}>Remove</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <button className="btn-primary" style={{ marginTop: 12 }} onClick={addVarOpex}>+ Add Item</button>
      </div>

      {/* Parameter dependencies (3.0 dependency DAG) */}
      <div className="card">
        <h2>Parameter Dependencies<HelpTip id="plant.dependencies" /></h2>
        <p style={{ color: "#868e96", fontSize: 13, marginBottom: 12 }}>
          Tie a parameter to others: <em>dependent = Σ weight × parent + offset</em>. A dependent is never
          sampled or varied on its own — Monte Carlo, sensitivity, and tornado all propagate its parents'
          values through the graph. Optional noise (Monte Carlo only) adds scatter around the implied value.
        </p>
        {rules.length === 0 && (
          <p style={{ color: "#868e96", fontSize: 13 }}>No dependencies defined.</p>
        )}
        {rules.map((rule) => (
          <div key={rule.target} style={{ border: "1px solid var(--border, #dee2e6)", borderRadius: 6, padding: 12, marginBottom: 10 }}>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 10, alignItems: "center", marginBottom: 8 }}>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Dependent</label>
              <select
                value={rule.target}
                onChange={(e) => setConfig((prev) => writeDep(prev, rule.target, { ...rule, target: e.target.value }))}
              >
                {availableTargets(rule.target).map((r) => <option key={r} value={r}>{refLabel(r)}</option>)}
              </select>
              <span style={{ fontSize: 14 }}>=</span>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {rule.parents.map((par, pi) => (
                  <div key={pi} style={{ display: "flex", gap: 6, alignItems: "center" }}>
                    {pi > 0 && <span style={{ fontSize: 13 }}>+</span>}
                    <input
                      type="number" step="any" style={{ width: 90 }} value={par.weight}
                      onChange={(e) => setConfig((prev) => writeDep(prev, rule.target, {
                        ...rule,
                        parents: rule.parents.map((q, qi) => (qi === pi ? { ...q, weight: +e.target.value } : q)),
                      }))}
                    />
                    <span style={{ fontSize: 13 }}>×</span>
                    <select
                      value={par.ref}
                      onChange={(e) => setConfig((prev) => writeDep(prev, rule.target, {
                        ...rule,
                        parents: rule.parents.map((q, qi) => (qi === pi ? { ...q, ref: e.target.value } : q)),
                      }))}
                    >
                      {parentChoices(rule, pi).map((r) => <option key={r} value={r}>{refLabel(r)}</option>)}
                    </select>
                    {rule.parents.length > 1 && (
                      <button
                        className="btn-danger" style={{ padding: "2px 8px", fontSize: 12 }}
                        onClick={() => setConfig((prev) => writeDep(prev, rule.target, {
                          ...rule, parents: rule.parents.filter((_, qi) => qi !== pi),
                        }))}
                      >×</button>
                    )}
                  </div>
                ))}
              </div>
              <span style={{ fontSize: 13 }}>+ offset</span>
              <input
                type="number" step="any" style={{ width: 90 }} value={rule.offset}
                onChange={(e) => setConfig((prev) => writeDep(prev, rule.target, { ...rule, offset: +e.target.value }))}
              />
            </div>
            <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
              <button
                className="btn-secondary" style={{ padding: "3px 10px", fontSize: 12 }}
                disabled={parentChoices(rule, null).length === 0}
                title={parentChoices(rule, null).length === 0 ? "Every other parameter is already a parent" : undefined}
                onClick={() => {
                  const ref = parentChoices(rule, null)[0];
                  if (!ref) return;
                  setConfig((prev) => writeDep(prev, rule.target, {
                    ...rule,
                    parents: [...rule.parents, { ref, weight: 1 }],
                  }));
                }}
              >+ Parent</button>
              <label style={{ fontSize: 13 }}>Noise std (MC, optional)</label>
              <input
                type="number" step="any" style={{ width: 100 }} placeholder="none"
                value={rule.noise ?? ""}
                onChange={(e) => setConfig((prev) => writeDep(prev, rule.target, {
                  ...rule, noise: e.target.value === "" ? null : +e.target.value,
                }))}
              />
              <button
                className="btn-danger" style={{ marginLeft: "auto", padding: "3px 10px", fontSize: 12 }}
                onClick={() => setConfig((prev) => clearDep(prev, rule.target))}
              >Remove</button>
            </div>
          </div>
        ))}
        <button
          className="btn-primary" style={{ marginTop: 4 }}
          disabled={availableTargets(null).length === 0 || nodeRefs.length < 2}
          onClick={() => {
            const target = availableTargets(null)[0];
            const parent = nodeRefs.find((r) => r !== target);
            if (!target || !parent) return;
            setConfig((prev) => writeDep(prev, null, { target, parents: [{ ref: parent, weight: 1 }], offset: 0, noise: null }));
          }}
        >+ Add Dependency</button>
      </div>

      {/* Save */}
      <div style={{ textAlign: "right", marginTop: 8 }}>
        {saveError && <span style={{ color: "#e63946", marginRight: 12, fontSize: 13 }}>{saveError}</span>}
        <button className="btn-primary" style={{ padding: "10px 32px", fontSize: 15 }} onClick={save}>
          {saved ? "Saved!" : "Save Configuration"}
        </button>
      </div>

      {pendingImport && (
        <div className="modal-overlay" onClick={() => setPendingImport(null)}>
          <div className="modal" style={{ maxWidth: 460 }} onClick={(e) => e.stopPropagation()}>
            <h2>Import plant settings</h2>
            <p style={{ fontSize: 14, margin: "8px 0 0" }}>
              Replace this plant's settings with those in <strong>{pendingImport.name}</strong>?
              Unsaved changes on this page are discarded. The equipment list is not changed.
            </p>
            <div className="modal-actions">
              <button className="btn-secondary" onClick={() => setPendingImport(null)}>Cancel</button>
              <button className="btn-primary" onClick={doImport}>Replace</button>
            </div>
          </div>
        </div>
      )}

      {uEdit && (
        <UncertaintyEditor
          title={uEditTitle(uEdit)}
          value={uEditValue(uEdit)}
          initialDistId={uEdit.distId}
          onSave={(block) => uEditSave(uEdit, block)}
          onClose={() => setUEdit(null)}
        />
      )}
    </div>
  );
}
