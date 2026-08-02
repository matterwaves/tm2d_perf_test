import tm2d
import numpy as np

import sys
import time

import vkdispatch as vd
import tm2d_utils as tu

vd.make_context(multi_queue=True, device_ids=[0])

output_radius = int(sys.argv[7])

if output_radius == 0:
    output_radius = None

atomic_coords = tu.load_coords_from_pdb("PDBs/6z6u_apoferritin.pdb")

print("Running TM2D with the following parameters:")

print("Sys args: {}".format(sys.argv))

print("Atom count: {}".format(len(atomic_coords)))

D_protein = tu.optics_functions.get_protein_radius(atomic_coords) * 2
ang_step = tu.crowther_ang_step_from_resolution(3, D_protein)

ang_step = 3.5

print(f"Protein diameter: {D_protein:.2f} A")
print(f"Crowther angular step: {ang_step:.2f} degrees")

defocus_count = int(sys.argv[6])

pixel_sizes = np.array([1.0])
defoci = np.arange(12000, 12000 + 25 * defocus_count, 25)
rotations = tu.get_orientations_healpix(
    angular_step_size=ang_step,
    psi_step_size=ang_step,
    region=tu.OrientationRegion(symmetry=sys.argv[5])
)

print(f"Defocus count: {len(defoci)}")
print(f"Rotation count: {len(rotations)}")
print(f"Output radius: {output_radius}")

params = tm2d.make_param_set(
    tm2d.make_ctf_set(
        tu.ctf_like_krios(
            defocus = None
        ),
        defocus = defoci
    ),
    rotations=rotations,
    pixel_sizes=pixel_sizes,
)

template_type = sys.argv[1]

micrograph_side_len = int(sys.argv[3])

micrographs= np.ones(
    (int(sys.argv[4]), micrograph_side_len, micrograph_side_len),
    dtype=np.float32
)

size_len = int(sys.argv[2])

start_time = time.time()

results = tm2d.ResultsPixel(micrographs.shape, output_radius=output_radius)

if template_type == "atomic":
    template = tm2d.TemplateAtomic(
        shape=(size_len, size_len),
        atomic_coords=atomic_coords
    )
elif template_type == "density":
    density = tu.file_loading.DensityData(
        density=np.ones((size_len, size_len, size_len), dtype=np.complex64),
        pixel_size=1.06
    )

    template = tm2d.TemplateDensity(
        density_array=density.density,
        density_pixel_size=density.pixel_size,
        transformed=True
    )
else:
    raise ValueError(f"Unknown template type: {template_type}")

plan = tm2d.Plan(
    template=template,
    comparator=tm2d.ComparatorCrossCorrelation(
        shape=micrographs.shape,
        template_shape=template.get_shape()
    ),
    results=results,
    ctf_params=params.ctf_set.ctf_params,
    template_batch_size=min(4, defocus_count),
    output_radius=output_radius,
    enable_rotation_weights=params.rotations_weights is not None
)

plan.set_data(micrographs)

run_start_time = time.time()
plan.run(params, enable_progress_bar=False, compile_results=False)

vd.queue_wait_idle()

print(f"Run Time: {time.time() - run_start_time}s\n")
print(f"Total Time: {time.time() - start_time}s\n")
