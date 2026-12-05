import * as THREE from 'three';

export interface ProceduralBuildResult {
  group: THREE.Group;
  isSteelBall: boolean;
  updateInternalAnimation?: (t: number) => void;
}

const PROCEDURAL_KEYWORDS = [
  'water molecule',
  'h2o',
  'co2',
  'carbon dioxide',
  'methane',
  'ch4',
  'oxygen atom',
  'hydrogen atom',
  'atom',
  'solar system',
  'wave',
  'human heart',
  'heart',
  'gear train',
  'planetary gear',
  'electrical circuit',
  'circuit',
  'steel ball',
];

export function isProceduralConcept(concept: string): boolean {
  const lower = concept.trim().toLowerCase();
  return PROCEDURAL_KEYWORDS.some((kw) => lower === kw || lower.includes(kw));
}

function makeMat(color: number, opts: { metalness?: number; roughness?: number; emissive?: number; emissiveIntensity?: number; side?: THREE.Side } = {}): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color,
    metalness: opts.metalness ?? 0.25,
    roughness: opts.roughness ?? 0.45,
    emissive: opts.emissive ?? 0x000000,
    emissiveIntensity: opts.emissiveIntensity ?? 0,
    side: opts.side ?? THREE.FrontSide,
  });
}

function buildAtom(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const nucleus = new THREE.Group();
  const protonMat = makeMat(0xef4444, { roughness: 0.35 });
  const neutronMat = makeMat(0x22c55e, { roughness: 0.35 });
  const nucleonGeo = new THREE.SphereGeometry(0.14, 16, 12);
  const offsets: Array<[number, number, number, boolean]> = [
    [0, 0, 0, true],
    [0.14, 0.09, -0.05, false],
    [-0.12, 0.11, 0.08, true],
    [0.08, -0.14, 0.1, false],
    [-0.1, -0.1, -0.11, true],
    [0.11, -0.04, -0.14, false],
  ];
  for (const [x, y, z, isProton] of offsets) {
    const m = new THREE.Mesh(nucleonGeo, isProton ? protonMat : neutronMat);
    m.position.set(x, y, z);
    nucleus.add(m);
  }
  group.add(nucleus);

  const ringMat = makeMat(0x38bdf8, { metalness: 0.4, roughness: 0.3, emissive: 0x0284c7, emissiveIntensity: 0.2 });
  const electronMat = makeMat(0xfde047, { emissive: 0xfacc15, emissiveIntensity: 0.5, roughness: 0.2 });
  const ringGeo = new THREE.TorusGeometry(0.95, 0.02, 10, 48);
  const eGeo = new THREE.SphereGeometry(0.08, 14, 10);

  const orbitalAngles: Array<[number, number, number]> = [
    [0, 0, 0],
    [Math.PI / 3, Math.PI / 6, 0],
    [-Math.PI / 3, Math.PI / 4, 0],
  ];
  const electrons: THREE.Mesh[] = [];

  for (const [rx, ry, rz] of orbitalAngles) {
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.set(rx, ry, rz);
    const electron = new THREE.Mesh(eGeo, electronMat);
    electron.position.set(0.95, 0, 0);
    ring.add(electron);
    electrons.push(electron);
    group.add(ring);
  }

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      const speeds = [2.4, 3.1, 2.7];
      electrons.forEach((e, idx) => {
        const ang = t * speeds[idx] + idx * 1.6;
        e.position.set(0.95 * Math.cos(ang), 0.95 * Math.sin(ang), 0);
      });
      nucleus.rotation.y = t * 0.6;
    },
  };
}

function buildMolecule(concept: string): ProceduralBuildResult {
  const lower = concept.toLowerCase();
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  type AtomSpec = { sym: string; pos: [number, number, number]; r: number; color: number };
  let atoms: AtomSpec[] = [];
  let bonds: Array<[number, number]> = [];

  if (lower.includes('water') || lower.includes('h2o')) {
    const halfAngle = THREE.MathUtils.degToRad(104.5 * 0.5);
    const d = 0.78;
    atoms = [
      { sym: 'O', pos: [0, 0.22, 0], r: 0.34, color: 0xef4444 },
      { sym: 'H', pos: [-d * Math.sin(halfAngle), 0.22 - d * Math.cos(halfAngle), 0], r: 0.21, color: 0xf8fafc },
      { sym: 'H', pos: [d * Math.sin(halfAngle), 0.22 - d * Math.cos(halfAngle), 0], r: 0.21, color: 0xf8fafc },
    ];
    bonds = [[0, 1], [0, 2]];
  } else if (lower.includes('co2') || lower.includes('carbon dioxide')) {
    atoms = [
      { sym: 'C', pos: [0, 0, 0], r: 0.32, color: 0x334155 },
      { sym: 'O', pos: [-0.88, 0, 0], r: 0.30, color: 0xef4444 },
      { sym: 'O', pos: [0.88, 0, 0], r: 0.30, color: 0xef4444 },
    ];
    bonds = [[0, 1], [0, 2]];
  } else if (lower.includes('methane') || lower.includes('ch4')) {
    const s = 0.54;
    atoms = [
      { sym: 'C', pos: [0, 0, 0], r: 0.33, color: 0x334155 },
      { sym: 'H', pos: [s, s, s], r: 0.20, color: 0xf8fafc },
      { sym: 'H', pos: [-s, -s, s], r: 0.20, color: 0xf8fafc },
      { sym: 'H', pos: [-s, s, -s], r: 0.20, color: 0xf8fafc },
      { sym: 'H', pos: [s, -s, -s], r: 0.20, color: 0xf8fafc },
    ];
    bonds = [[0, 1], [0, 2], [0, 3], [0, 4]];
  } else {
    atoms = [
      { sym: 'C', pos: [-0.45, 0, 0], r: 0.30, color: 0x334155 },
      { sym: 'C', pos: [0.35, 0, 0], r: 0.30, color: 0x334155 },
      { sym: 'O', pos: [0.82, 0.45, 0], r: 0.28, color: 0xef4444 },
      { sym: 'H', pos: [1.22, 0.18, 0], r: 0.18, color: 0xf8fafc },
    ];
    bonds = [[0, 1], [1, 2], [2, 3]];
  }

  for (const a of atoms) {
    const mesh = new THREE.Mesh(
      new THREE.SphereGeometry(a.r, 24, 18),
      makeMat(a.color, { roughness: 0.28, metalness: 0.12 })
    );
    mesh.position.set(...a.pos);
    group.add(mesh);
  }

  const bondMat = makeMat(0xcbd5e1, { roughness: 0.4, metalness: 0.35 });
  const up = new THREE.Vector3(0, 1, 0);
  for (const [ia, ib] of bonds) {
    const va = new THREE.Vector3(...atoms[ia].pos);
    const vb = new THREE.Vector3(...atoms[ib].pos);
    const diff = new THREE.Vector3().subVectors(vb, va);
    const len = diff.length();
    if (len > 0.001) {
      const cyl = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.065, len, 12), bondMat);
      cyl.position.copy(va).addScaledVector(diff, 0.5);
      cyl.quaternion.setFromUnitVectors(up, diff.clone().normalize());
      group.add(cyl);
    }
  }

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      group.rotation.y = t * 0.45;
      group.rotation.x = Math.sin(t * 0.9) * 0.14;
    },
  };
}

function buildSolarSystem(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const sun = new THREE.Mesh(
    new THREE.SphereGeometry(0.32, 24, 18),
    makeMat(0xf59e0b, { emissive: 0xf97316, emissiveIntensity: 0.65, roughness: 0.25 })
  );
  group.add(sun);

  const planetSpecs: Array<{ dist: number; size: number; color: number; speed: number; ringed?: boolean }> = [
    { dist: 0.52, size: 0.05, color: 0x94a3b8, speed: 3.1 },
    { dist: 0.72, size: 0.08, color: 0xfde047, speed: 2.3 },
    { dist: 0.95, size: 0.09, color: 0x3b82f6, speed: 1.7 },
    { dist: 1.18, size: 0.07, color: 0xef4444, speed: 1.3 },
    { dist: 1.48, size: 0.14, color: 0xfdba74, speed: 0.8, ringed: true },
  ];

  const orbitMat = makeMat(0x64748b, { roughness: 0.8 });
  const planets: Array<{ node: THREE.Group; dist: number; speed: number }> = [];

  for (const p of planetSpecs) {
    const orbitRing = new THREE.Mesh(new THREE.TorusGeometry(p.dist, 0.007, 6, 48), orbitMat);
    orbitRing.rotation.x = Math.PI / 2;
    group.add(orbitRing);

    const pNode = new THREE.Group();
    const pMesh = new THREE.Mesh(new THREE.SphereGeometry(p.size, 18, 14), makeMat(p.color, { roughness: 0.4 }));
    pNode.add(pMesh);
    if (p.ringed) {
      const satRing = new THREE.Mesh(
        new THREE.TorusGeometry(p.size * 1.7, 0.018, 6, 28),
        makeMat(0xfde68a, { roughness: 0.5 })
      );
      satRing.rotation.x = Math.PI / 2.4;
      pNode.add(satRing);
    }
    pNode.position.set(p.dist, 0, 0);
    group.add(pNode);
    planets.push({ node: pNode, dist: p.dist, speed: p.speed });
  }

  group.rotation.x = 0.35;

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      sun.rotation.y = t * 0.4;
      for (const p of planets) {
        const a = t * p.speed;
        p.node.position.set(p.dist * Math.cos(a), 0, p.dist * Math.sin(a));
      }
    },
  };
}

function buildWave(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const nx = 26;
  const nz = 10;
  const geo = new THREE.PlaneGeometry(2.2, 0.9, nx - 1, nz - 1);
  geo.rotateX(-Math.PI / 2);

  const waveMesh = new THREE.Mesh(
    geo,
    makeMat(0x0ea5e9, { roughness: 0.25, metalness: 0.25, side: THREE.DoubleSide })
  );
  group.add(waveMesh);

  const axisMesh = new THREE.Mesh(
    new THREE.CylinderGeometry(0.015, 0.015, 2.35, 8),
    makeMat(0x94a3b8)
  );
  axisMesh.rotation.z = Math.PI / 2;
  group.add(axisMesh);

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      const pos = geo.attributes.position as THREE.BufferAttribute;
      for (let i = 0; i < pos.count; i += 1) {
        const x = pos.getX(i);
        pos.setY(i, 0.32 * Math.sin(x * 3.8 - t * 4.0));
      }
      pos.needsUpdate = true;
      geo.computeVertexNormals();
    },
  };
}

function buildHeart(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const heartMat = makeMat(0xe11d48, { roughness: 0.32, metalness: 0.1 });
  const vent = new THREE.Mesh(new THREE.SphereGeometry(0.48, 22, 18), heartMat);
  vent.scale.set(0.85, 1.12, 0.78);
  group.add(vent);

  const atrL = new THREE.Mesh(new THREE.SphereGeometry(0.28, 16, 14), makeMat(0xbe123c, { roughness: 0.35 }));
  atrL.position.set(-0.26, 0.38, -0.04);
  group.add(atrL);

  const atrR = new THREE.Mesh(new THREE.SphereGeometry(0.26, 16, 14), makeMat(0x9f1239, { roughness: 0.35 }));
  atrR.position.set(0.24, 0.38, -0.04);
  group.add(atrR);

  const aorta = new THREE.Mesh(
    new THREE.TorusGeometry(0.22, 0.08, 12, 24, Math.PI * 1.15),
    makeMat(0xef4444, { roughness: 0.3 })
  );
  aorta.position.set(0.02, 0.52, 0);
  aorta.rotation.z = Math.PI * 0.15;
  group.add(aorta);

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      const pulse = Math.pow(Math.sin(t * 4.8), 6) * 0.14;
      const s = 1 + pulse;
      vent.scale.set(0.85 * s, 1.12 * s * 1.04, 0.78 * s);
      atrL.scale.setScalar(1 - pulse * 0.45);
      atrR.scale.setScalar(1 - pulse * 0.45);
    },
  };
}

function createGearMesh(radius: number, teeth: number, thickness: number, color: number): THREE.Group {
  const gear = new THREE.Group();
  const mat = makeMat(color, { metalness: 0.72, roughness: 0.28 });
  const disc = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.85, radius * 0.85, thickness, 24), mat);
  disc.rotation.x = Math.PI / 2;
  gear.add(disc);

  const toothGeo = new THREE.BoxGeometry(radius * 0.22, radius * 0.25, thickness * 0.92);
  for (let i = 0; i < teeth; i += 1) {
    const a = (i / teeth) * Math.PI * 2;
    const tooth = new THREE.Mesh(toothGeo, mat);
    tooth.position.set(Math.cos(a) * radius * 0.92, Math.sin(a) * radius * 0.92, 0);
    tooth.rotation.z = a - Math.PI / 2;
    gear.add(tooth);
  }
  return gear;
}

function buildGearTrain(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const gear1 = createGearMesh(0.56, 12, 0.16, 0x94a3b8);
  gear1.position.set(-0.46, -0.1, 0);
  group.add(gear1);

  const gear2 = createGearMesh(0.38, 8, 0.16, 0xf59e0b);
  gear2.position.set(0.45, -0.1, 0);
  group.add(gear2);

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      gear1.rotation.z = t * 1.8;
      gear2.rotation.z = -t * 1.8 * (12 / 8) + Math.PI / 8;
    },
  };
}

function buildCircuit(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const wireMat = makeMat(0xd97706, { metalness: 0.75, roughness: 0.25 });
  const wireTop = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.5, 10), wireMat);
  wireTop.rotation.z = Math.PI / 2;
  wireTop.position.set(0, 0.62, 0);
  group.add(wireTop);

  const wireBot = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.5, 10), wireMat);
  wireBot.rotation.z = Math.PI / 2;
  wireBot.position.set(0, -0.62, 0);
  group.add(wireBot);

  const wireL = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.24, 10), wireMat);
  wireL.position.set(-0.75, 0, 0);
  group.add(wireL);

  const wireR = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.24, 10), wireMat);
  wireR.position.set(0.75, 0, 0);
  group.add(wireR);

  const battery = new THREE.Mesh(
    new THREE.CylinderGeometry(0.13, 0.13, 0.42, 14),
    makeMat(0x1e293b, { metalness: 0.4, roughness: 0.4 })
  );
  battery.position.set(-0.75, 0, 0);
  group.add(battery);

  const resistor = new THREE.Mesh(
    new THREE.BoxGeometry(0.36, 0.14, 0.14),
    makeMat(0xfde68a, { roughness: 0.5 })
  );
  resistor.position.set(0, 0.62, 0);
  group.add(resistor);

  const led = new THREE.Mesh(
    new THREE.SphereGeometry(0.16, 16, 12),
    makeMat(0x22c55e, { emissive: 0x22c55e, emissiveIntensity: 0.65, roughness: 0.2 })
  );
  led.position.set(0.75, 0, 0);
  group.add(led);

  const electrons: THREE.Mesh[] = [];
  const eGeo = new THREE.SphereGeometry(0.055, 10, 10);
  const eMat = makeMat(0xfef08a, { emissive: 0xfacc15, emissiveIntensity: 0.8 });
  for (let i = 0; i < 4; i += 1) {
    const e = new THREE.Mesh(eGeo, eMat);
    group.add(e);
    electrons.push(e);
  }

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      const perim = 5.48;
      const speed = 1.7;
      electrons.forEach((e, idx) => {
        const d = (t * speed + idx * (perim / 4)) % perim;
        if (d < 1.24) {
          e.position.set(-0.75, -0.62 + d, 0);
        } else if (d < 2.74) {
          e.position.set(-0.75 + (d - 1.24), 0.62, 0);
        } else if (d < 3.98) {
          e.position.set(0.75, 0.62 - (d - 2.74), 0);
        } else {
          e.position.set(0.75 - (d - 3.98), -0.62, 0);
        }
      });
    },
  };
}

function buildSteelBall(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:${concept}`;

  const radius = 0.58;
  const body = new THREE.Mesh(
    new THREE.SphereGeometry(radius, 36, 28),
    makeMat(0x22c55e, { metalness: 0.85, roughness: 0.2, emissive: 0x064e3b, emissiveIntensity: 0.22 })
  );
  group.add(body);

  const darkBandMat = makeMat(0x14532d, { metalness: 0.9, roughness: 0.3 });
  const eqBand = new THREE.Mesh(new THREE.TorusGeometry(radius + 0.008, 0.025, 10, 48), darkBandMat);
  eqBand.rotation.x = Math.PI / 2;
  group.add(eqBand);

  const mxBand = new THREE.Mesh(new THREE.TorusGeometry(radius + 0.008, 0.025, 10, 48), darkBandMat);
  mxBand.rotation.y = Math.PI / 2;
  group.add(mxBand);

  const mzBand = new THREE.Mesh(new THREE.TorusGeometry(radius + 0.008, 0.025, 10, 48), darkBandMat);
  group.add(mzBand);

  const medallionMat = makeMat(0x86efac, { metalness: 0.92, roughness: 0.16 });
  const cardinals: Array<[number, number, number]> = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
  ];
  const zAxis = new THREE.Vector3(0, 0, 1);
  for (const [nx, ny, nz] of cardinals) {
    const dir = new THREE.Vector3(nx, ny, nz);
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.17, 0.026, 8, 24), medallionMat);
    ring.position.copy(dir).multiplyScalar(radius - 0.01);
    ring.quaternion.setFromUnitVectors(zAxis, dir);
    group.add(ring);
  }

  return {
    group,
    isSteelBall: true,
    updateInternalAnimation: (t: number) => {
      group.rotation.x = 0.18 * Math.sin(t * 1.4);
    },
  };
}

function buildFallbackConceptModel(concept: string): ProceduralBuildResult {
  const group = new THREE.Group();
  group.name = `procedural:fallback:${concept}`;

  const core = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.54, 1),
    makeMat(0x3b82f6, { metalness: 0.35, roughness: 0.35 })
  );
  group.add(core);

  const wire = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.64, 1),
    new THREE.MeshBasicMaterial({ color: 0xf59e0b, wireframe: true })
  );
  group.add(wire);

  return {
    group,
    isSteelBall: false,
    updateInternalAnimation: (t: number) => {
      wire.rotation.y = -t * 0.4;
    },
  };
}

export function buildProceduralModel(concept: string): ProceduralBuildResult {
  const lower = concept.trim().toLowerCase();

  if (lower.includes('steel ball') || lower.includes('steel_ball') || lower === 'gyro' || lower.includes('jojo')) {
    return buildSteelBall(concept);
  }
  if (lower.includes('atom')) {
    return buildAtom(concept);
  }
  if (lower.includes('water') || lower.includes('h2o') || lower.includes('co2') || lower.includes('carbon dioxide') || lower.includes('methane') || lower.includes('ch4') || lower.includes('molecule')) {
    return buildMolecule(concept);
  }
  if (lower.includes('solar system')) {
    return buildSolarSystem(concept);
  }
  if (lower.includes('wave')) {
    return buildWave(concept);
  }
  if (lower.includes('heart')) {
    return buildHeart(concept);
  }
  if (lower.includes('gear') || lower.includes('mechanical')) {
    return buildGearTrain(concept);
  }
  if (lower.includes('circuit')) {
    return buildCircuit(concept);
  }
  return buildFallbackConceptModel(concept);
}
