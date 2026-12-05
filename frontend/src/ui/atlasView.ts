import type { AssetManifest, CatalogModelEntry } from '../types/mirror.js';

export interface AtlasViewCallbacks {
  onSummon: (entry: CatalogModelEntry) => void;
}

const CATEGORY_SHORT_LABELS: Record<string, string> = {
  'Astronomy and Space': 'Astronomy',
  'Chemistry and the Periodic Table': 'Chemistry',
  'Physics and Mathematics': 'Physics',
  'Biology and Human Anatomy': 'Biology',
  'Animals and Wildlife': 'Animals',
  'Sports Equipment and Balls': 'Sports',
  'Vehicles and Transportation': 'Vehicles',
  'Engineering, Machines and Technology': 'Engineering',
  'Everyday Objects and Furniture': 'Everyday',
  'Geography, Earth Science and Environment': 'Geography',
  'History, Architecture and Culture': 'History',
};

export class AtlasView {
  readonly element: HTMLElement;
  private callbacks: AtlasViewCallbacks;
  private models: CatalogModelEntry[] = [];
  private categories: string[] = [];
  private activeCategory = 'All';
  private searchQuery = '';
  private pageLimit = 48;

  private searchInput!: HTMLInputElement;
  private categoryBarEl!: HTMLElement;
  private countLabelEl!: HTMLElement;
  private gridEl!: HTMLElement;
  private loadMoreBtn!: HTMLButtonElement;

  constructor(callbacks: AtlasViewCallbacks) {
    this.callbacks = callbacks;
    this.element = document.createElement('section');
    this.element.className = 'atlas-view is-hidden';
    this.element.setAttribute('aria-label', '3D Concept Atlas');

    this.buildDom();
  }

  private buildDom(): void {
    const headerCard = document.createElement('div');
    headerCard.className = 'doodle-card atlas-header-card tape-top-left';
    headerCard.innerHTML = `
      <div class="atlas-top-row">
        <div>
          <h2 class="atlas-title">3D Concept Atlas</h2>
          <p class="atlas-subtitle" data-role="atlas-count">Loading local CC0-1.0 3D asset library…</p>
        </div>
        <div class="atlas-search-wrap">
          <input
            type="search"
            class="doodle-input"
            data-testid="atlas-search"
            placeholder="Search 220 models (e.g. Saturn, Atom, Dog)..."
            aria-label="Search 3D Concept Atlas"
          />
        </div>
      </div>
      <div class="atlas-categories" data-role="atlas-categories"></div>
    `;

    this.searchInput = headerCard.querySelector('[data-testid="atlas-search"]') as HTMLInputElement;
    this.categoryBarEl = headerCard.querySelector('[data-role="atlas-categories"]') as HTMLElement;
    this.countLabelEl = headerCard.querySelector('[data-role="atlas-count"]') as HTMLElement;

    this.searchInput.addEventListener('input', () => {
      this.searchQuery = this.searchInput.value.trim().toLowerCase();
      this.pageLimit = 48;
      this.renderCards();
    });

    this.gridEl = document.createElement('div');
    this.gridEl.className = 'atlas-grid';

    const footerWrap = document.createElement('div');
    footerWrap.className = 'atlas-footer';
    this.loadMoreBtn = document.createElement('button');
    this.loadMoreBtn.type = 'button';
    this.loadMoreBtn.className = 'doodle-btn doodle-btn--accent is-hidden';
    this.loadMoreBtn.textContent = 'Show More Models';
    this.loadMoreBtn.addEventListener('click', () => {
      this.pageLimit += 48;
      this.renderCards();
    });
    footerWrap.appendChild(this.loadMoreBtn);

    this.element.append(headerCard, this.gridEl, footerWrap);
  }

  setManifest(manifest: AssetManifest): void {
    this.models = manifest.models ?? [];
    const seen = new Set<string>();
    const cats: string[] = [];
    for (const m of this.models) {
      if (m.category && !seen.has(m.category)) {
        seen.add(m.category);
        cats.push(m.category);
      }
    }
    this.categories = cats;
    this.renderCategories();
    this.renderCards();
  }

  private renderCategories(): void {
    this.categoryBarEl.innerHTML = '';
    const allBtn = document.createElement('button');
    allBtn.type = 'button';
    allBtn.className = `doodle-chip ${this.activeCategory === 'All' ? 'is-active' : ''}`;
    allBtn.textContent = `All (${this.models.length})`;
    allBtn.addEventListener('click', () => {
      this.activeCategory = 'All';
      this.pageLimit = 48;
      this.renderCategories();
      this.renderCards();
    });
    this.categoryBarEl.appendChild(allBtn);

    for (const cat of this.categories) {
      const count = this.models.filter((m) => m.category === cat).length;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `doodle-chip ${this.activeCategory === cat ? 'is-active' : ''}`;
      btn.textContent = `${CATEGORY_SHORT_LABELS[cat] ?? cat} (${count})`;
      btn.addEventListener('click', () => {
        this.activeCategory = cat;
        this.pageLimit = 48;
        this.renderCategories();
        this.renderCards();
      });
      this.categoryBarEl.appendChild(btn);
    }
  }

  private getFilteredModels(): CatalogModelEntry[] {
    return this.models.filter((m) => {
      if (this.activeCategory !== 'All' && m.category !== this.activeCategory) {
        return false;
      }
      if (!this.searchQuery) return true;
      const q = this.searchQuery;
      return (
        m.name.toLowerCase().includes(q) ||
        m.category.toLowerCase().includes(q) ||
        m.subcategory.toLowerCase().includes(q) ||
        m.description.toLowerCase().includes(q) ||
        m.aliases.some((a) => a.toLowerCase().includes(q))
      );
    });
  }

  private renderCards(): void {
    const filtered = this.getFilteredModels();
    const visible = filtered.slice(0, this.pageLimit);

    this.countLabelEl.textContent = `Showing ${visible.length} of ${filtered.length} local CC0-1.0 3D models (${this.models.length} total)`;
    this.gridEl.innerHTML = '';

    if (visible.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'doodle-card atlas-empty';
      empty.textContent = 'No matching 3D models found. Try searching "Saturn", "Atom", or "Dog".';
      this.gridEl.appendChild(empty);
      this.loadMoreBtn.classList.add('is-hidden');
      return;
    }

    for (const entry of visible) {
      const card = document.createElement('article');
      card.className = 'doodle-card atlas-card';
      const shortCat = CATEGORY_SHORT_LABELS[entry.category] ?? entry.category;
      const aliases = entry.aliases.slice(0, 3).join(', ');
      const sizeKb = Math.max(1, Math.round((entry.size_bytes || 0) / 1024));

      card.innerHTML = `
        <div class="atlas-card-top">
          <span class="pill-badge">${this.escapeHtml(shortCat)}</span>
          <span class="mono-label">${entry.triangles.toLocaleString()} tris · ${sizeKb} KB</span>
        </div>
        <h3 class="atlas-card-title">${this.escapeHtml(entry.name)}</h3>
        <p class="atlas-card-desc">${this.escapeHtml(entry.description)}</p>
        ${aliases ? `<p class="atlas-card-aliases">Aliases: ${this.escapeHtml(aliases)}</p>` : ''}
        <div class="atlas-card-actions">
          <button type="button" class="doodle-btn doodle-btn--primary atlas-summon-btn">Summon to Mirror</button>
        </div>
      `;

      const summonBtn = card.querySelector('.atlas-summon-btn') as HTMLButtonElement;
      summonBtn.addEventListener('click', () => this.callbacks.onSummon(entry));
      this.gridEl.appendChild(card);
    }

    if (filtered.length > visible.length) {
      this.loadMoreBtn.classList.remove('is-hidden');
      this.loadMoreBtn.textContent = `Show More (${filtered.length - visible.length} remaining)`;
    } else {
      this.loadMoreBtn.classList.add('is-hidden');
    }
  }

  setVisible(visible: boolean): void {
    this.element.classList.toggle('is-hidden', !visible);
  }

  private escapeHtml(str: string): string {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }
}
