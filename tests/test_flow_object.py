import copy
import pytest

import numpy as np
import opensimplex

import topotoolbox as topo


def isequivalent(s1 : topo.FlowObject, s2 : topo.FlowObject):
    e1 = set(zip(zip(*s1.source_indices),zip(*s1.target_indices)))
    e2 = set(zip(zip(*s2.source_indices),zip(*s2.target_indices)))

    return (s1.shape == s2.shape) and (e1 == e2)


@pytest.fixture
def wide_dem():
    return topo.gen_random(rows=64, columns=128, seed=12)


@pytest.fixture
def order_dems():
    opensimplex.seed(12)

    x = np.arange(0, 128)
    y = np.arange(0, 256)

    cdem = topo.GridObject()
    cdem.z = np.array(
        64 * (opensimplex.noise2array(x/13, y/13) + 1), dtype=np.float32)
    cdem.cellsize = 13.0

    fdem = topo.GridObject()
    fdem.z = np.asfortranarray(cdem.z)
    fdem.cellsize = 13.0

    return [cdem, fdem]

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_flowobject(wide_dem, method, sink_resolution):
    dem = wide_dem
    original_dem = dem.z.copy()
    fd = topo.FlowObject(dem, method=method, sink_resolution=sink_resolution)

    assert topo.validate_alignment(dem, fd)

    # Ensure that the source and target arrays contain valid pixel indices
    assert np.all((0 <= fd.source) & (fd.source < np.prod(dem.shape)))
    assert np.all((0 <= fd.target) & (fd.target < np.prod(dem.shape)))

    # Run flow_accumulation at least once during the tests
    acc = fd.flow_accumulation()

    assert topo.validate_alignment(fd, acc)

    # Ensure that FlowObject does not modify the original DEM
    assert np.all(dem.z == original_dem)

    visited = np.zeros_like(dem, dtype=np.uint8)
    for (u, v) in zip(fd.source, fd.target):
        visited[np.unravel_index(u, dem.shape)] += 1

        assert visited[np.unravel_index(v, dem.shape)] == 0

    # All pixels with no outgoing edges should be on the boundary
    bc = np.ones_like(dem, dtype=np.uint8)
    bc[1:-1, 1:-1] = 0
    assert np.all(bc[visited == 0] == 1)

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_flowobject_order(order_dems, method, sink_resolution):
    cdem, fdem = order_dems

    cfd = topo.FlowObject(cdem, method=method, sink_resolution=sink_resolution)
    ffd = topo.FlowObject(fdem, method=method, sink_resolution=sink_resolution)

    assert isequivalent(cfd, ffd)

def test_flowobject_grid(wide_dem):
    fd = topo.FlowObject(wide_dem)

    z = fd.grid(wide_dem)
    assert np.array_equal(z, wide_dem)

    assert z.georef == wide_dem.georef
    assert z.bounds == wide_dem.bounds

    z = fd.grid(wide_dem, dtype=np.int64)
    assert z.z.dtype == np.int64

    z = fd.grid(wide_dem, copy=True)
    z[0, 0] = np.nan
    assert not np.isnan(wide_dem.z[0, 0])

    assert np.array_equal(fd.grid(wide_dem), fd.grid(wide_dem, copy=True))

    a = np.zeros(fd.shape, dtype=np.float32)

    z = fd.grid(a, dtype=np.float32, copy=False)
    a[0, 0] = 1.0
    assert z[0, 0] == 1.0

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_flow_accumulation_order(order_dems, method, sink_resolution):
    cdem, fdem = order_dems

    cfd = topo.FlowObject(cdem, method=method, sink_resolution=sink_resolution)
    ffd = topo.FlowObject(fdem, method=method, sink_resolution=sink_resolution)

    ca = cfd.flow_accumulation()
    fa = ffd.flow_accumulation()

    assert np.array_equal(ca, fa)


@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_drainagebasins_nested_outlets(order_dems, sink_resolution):
    for dem in order_dems:
        fd = topo.FlowObject(dem, sink_resolution=sink_resolution)
        s = topo.StreamObject(fd, threshold=100)

        # Many confluences lie upstream of other confluences
        outlets = s.stream[s.streampoi('confluences')]
        basins = np.ravel(fd.drainagebasins(outlets), order=fd.order)

        labels = np.arange(1, len(outlets) + 1)
        assert np.array_equal(basins[outlets], labels)

        # Every other pixel is in the same basin as its downstream
        # neighbor
        i = ~np.isin(fd.source, outlets)
        assert np.array_equal(basins[fd.source[i]], basins[fd.target[i]])

        # Pixels that do not drain to any of the outlets are zero
        ends = np.setdiff1d(fd.getoutlets(), outlets)
        assert np.all(basins[ends] == 0)


@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_drainagebasins_order(order_dems, method, sink_resolution):
    cdem, fdem = order_dems

    cfd = topo.FlowObject(cdem, method=method, sink_resolution=sink_resolution)
    ffd = topo.FlowObject(fdem, method=method, sink_resolution=sink_resolution)

    cdb = cfd.drainagebasins()
    fdb = ffd.drainagebasins()

    # This testing logic is rather complicated, so please excuse the
    # length explanation.

    # The two sets of labels are identical up to a bijection between
    # the label sets. We construct that bijection here. We need the
    # set of unique labels, `us`, the indices of a representative pixel
    # in the drainage basins array that has each label, `idxs`, and, for
    # each pixel, the index of its label in the label set, `invs`. If we
    # have B basins in an N x M DEM, `us` is a length B array of basin
    # labels, `idxs` is an length B array of pixel indices and `invs` is
    # an N x M array of the indices [0,B-1) into the `us`
    # array. Fortunately np.unique can provide all of these.
    cus, cidxs, cinvs = np.unique(cdb, return_index=True, return_inverse=True)
    fus, fidxs, finvs = np.unique(fdb, return_index=True, return_inverse=True)

    # Now we construct the bijection and apply it to reconstruct the
    # column-major and row-major drainage basins. Below the "main array"
    # refers to the array whose pattern we are trying to reconstruct
    # and the "alternate array" is the one we reconstruct from.

    # First, we use the `idxs` of the alternate array to extract the
    # `invs` of the main array at each of the representative
    # pixels. Then we index into the `us` of the main array to find
    # the labels assigned to each of the representative pixels /in the
    # order in which they show up in the alternate `idxs` array/,
    # which is also the order of the labels in the alternate `us`
    # array. This array represents the bijection between the main
    # labels and the alternate labels. When we index into this length
    # B array with the alternate `invs`, we will get the main labels
    # that should be assigned to each pixel in the alternate array if
    # the two arrays are identical up to the bijection.
    frec = fus[np.take(finvs, cidxs)][cinvs]

    # Now we test that the reconstructed array is identical to the
    # main array. We use flatten because older versions of numpy
    # return different `invs` of different dimensions.
    assert np.array_equal(frec.flatten(), fdb.z.flatten())

    # Having done this once, we might as well do it with the main and
    # alternate arrays swapped.
    crec = cus[np.take(cinvs, fidxs)][finvs]
    assert np.array_equal(crec.flatten(), cdb.z.flatten())


@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_ezgetnal(wide_dem, method, sink_resolution):
    fd = topo.FlowObject(wide_dem, method=method, sink_resolution=sink_resolution)

    z = fd.ezgetnal(wide_dem)
    z2 = fd.ezgetnal(z.z)
    z3 = fd.ezgetnal(wide_dem, dtype=np.float64)

    assert isinstance(z, topo.GridObject)
    assert isinstance(z2, np.ndarray)
    assert isinstance(z3, topo.GridObject)

    # ezgetnal is idempotent
    assert np.array_equal(z, wide_dem)
    assert np.array_equal(z.z, z2)
    assert np.array_equal(z3, wide_dem)

    # ezgetnal should always return a copy
    assert z is not wide_dem
    assert z2 is not z.z
    assert z3 is not wide_dem

    # ezgetnal with dtype should return array of that dtype
    assert z3.z.dtype is np.dtype(np.float64)

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_flowpathextract(wide_dem, method, sink_resolution):
    fd = topo.FlowObject(wide_dem, method=method, sink_resolution=sink_resolution)
    s = topo.StreamObject(fd)

    assert topo.validate_alignment(wide_dem, fd)
    assert topo.validate_alignment(wide_dem, s)

    ch = s.streampoi('channelheads')

    for c in s.stream[ch]:

        s2 = topo.StreamObject(fd, channelheads=fd.unravel_index(c))

        assert topo.validate_alignment(wide_dem, s2)

        idxs = fd.flowpathextract(c)

        # NOTE(wkearn): StreamObject's stream nodes are not
        # necessarily topologically sorted, whereas the flow path
        # returned by flowpathextract is topologically sorted. The two
        # arrays will contain the same elements but in different
        # orders. We therefore verify that idxs is the one and only
        # flow path in s2 by reconstructing the topological order of
        # s2.stream from the edge list.
        assert len(idxs) == len(s2.source) + 1
        for e in np.arange(len(s2.source)):
            u = s2.stream[s2.source[e]]
            v = s2.stream[s2.target[e]]
            assert idxs[e] == u
            assert idxs[e + 1] == v

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_flowpathextract_order(order_dems, method, sink_resolution):
    cdem, fdem = order_dems

    cfd = topo.FlowObject(cdem, method=method, sink_resolution=sink_resolution)
    ffd = topo.FlowObject(fdem, method=method, sink_resolution=sink_resolution)

    # Convert the row-major linear index to column-major
    ci = np.ravel_multi_index((37, 109), cfd.shape, order=cfd.order)
    fi = np.ravel_multi_index((37, 109), ffd.shape, order=ffd.order)

    cp = cfd.flowpathextract(ci)
    fp = ffd.flowpathextract(fi)

    # Convert the column-major flow path indices to row-major
    fpc = np.ravel_multi_index(ffd.unravel_index(fp),
                               cfd.shape, order=cfd.order)

    assert np.array_equal(cp, fpc)

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_distance_order(order_dems, method, sink_resolution):
    cdem, fdem = order_dems

    cfd = topo.FlowObject(cdem, method=method, sink_resolution=sink_resolution)
    ffd = topo.FlowObject(fdem, method=method, sink_resolution=sink_resolution)

    cd = cfd.node_to_node_distance()
    fd = ffd.node_to_node_distance()

    cdg = np.zeros(cfd.shape)
    fdg = np.zeros(ffd.shape)

    cdg[cfd.source_indices] = cd
    fdg[ffd.source_indices] = fd

    assert np.array_equal(cdg, fdg)

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_imposemin(wide_dem, method, sink_resolution):
    original_dem = wide_dem.z.copy()
    fd = topo.FlowObject(wide_dem, method=method, sink_resolution=sink_resolution)

    g0 = (wide_dem.z[fd.source_indices] -
          wide_dem.z[fd.target_indices])/fd.node_to_node_distance()

    # Make sure that the test array has slopes less than the imposed minimum
    assert not np.all(g0 >= 0.1 - 1e-6)

    for minimum_slope in [0.0, 0.001, 0.01, 0.1]:
        min_dem = topo.imposemin(fd, wide_dem, minimum_slope)

        # The carved dem should not be above the original
        assert np.all(min_dem.z <= wide_dem)

        # The gradient along the flow network should be greater than or
        # equal to the defined slope within some numerical error
        g = (min_dem.z[fd.source_indices] -
             min_dem.z[fd.target_indices])/fd.node_to_node_distance()
        assert np.all(g >= minimum_slope - 1e-6)

        # imposemin should not modify the original array
        assert np.array_equal(original_dem, wide_dem.z)

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_imposemin_f64(wide_dem, method, sink_resolution):
    original_dem = np.array(wide_dem, dtype=np.float64)

    fd = topo.FlowObject(wide_dem, method=method, sink_resolution=sink_resolution)

    z = np.array(wide_dem.z, dtype=np.float64)

    min_dem = topo.imposemin(fd, z, 0.001)

    assert np.all(min_dem <= z)

    g = (min_dem[fd.source_indices] -
         min_dem[fd.target_indices])/fd.node_to_node_distance()
    assert np.all(g >= 0.001 - 1e-6)

    # imposemin should not modify the original array
    assert np.array_equal(original_dem, z)

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_imposemin_order(order_dems, method, sink_resolution):
    cdem, fdem = order_dems

    cfd = topo.FlowObject(cdem, method=method, sink_resolution=sink_resolution)
    ffd = topo.FlowObject(fdem, method=method, sink_resolution=sink_resolution)

    cminslope = topo.imposemin(cfd, cdem, minimum_slope=0.001)
    fminslope = topo.imposemin(ffd, fdem, minimum_slope=0.001)

    assert np.array_equal(cminslope, fminslope)

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_downstream_distance_order(order_dems, method, sink_resolution):
    cdem, fdem = order_dems

    cfd = topo.FlowObject(cdem, method=method, sink_resolution=sink_resolution)
    ffd = topo.FlowObject(fdem, method=method, sink_resolution=sink_resolution)

    cd = cfd.downstream_distance()
    fd = ffd.downstream_distance()

    assert np.array_equal(cd, fd)

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_upstream_distance_order(order_dems, method, sink_resolution):
    cdem, fdem = order_dems

    cfd = topo.FlowObject(cdem, method=method, sink_resolution=sink_resolution)
    ffd = topo.FlowObject(fdem, method=method, sink_resolution=sink_resolution)

    cd = cfd.upstream_distance()
    fd = ffd.upstream_distance()

    assert np.array_equal(cd, fd)

# Issue #424: make sure that indexing with the return value of
# dependencemap and influencemap returns a subset of the given
# array. Also check to make sure that dependencemap and influencemap
# actually propagate values up and downstream by making sure there are
# active pixels that are not part of the original mask
@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_dependence_map_indexing(wide_dem, method, sink_resolution):
    fd = topo.FlowObject(wide_dem, method=method, sink_resolution=sink_resolution)

    mask = wide_dem.z == np.min(wide_dem)

    d = fd.dependencemap(mask)
    assert np.any(d.z & np.invert(mask))
    assert wide_dem.z[d.z].size < wide_dem.z.size

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_influence_map_indexing(wide_dem, method, sink_resolution):
    fd = topo.FlowObject(wide_dem, method=method, sink_resolution=sink_resolution)

    mask = wide_dem.z == np.max(wide_dem)

    i = fd.influencemap(mask)

    assert np.any(i.z & np.invert(mask))
    assert wide_dem.z[i.z].size < wide_dem.z.size

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_dependence_map_order(order_dems, method, sink_resolution):
    cdem, fdem = order_dems
    l_c = cdem.duplicate_with_new_data(np.zeros(cdem.shape, dtype = bool, order = 'C'))
    l_f = fdem.duplicate_with_new_data(np.zeros(fdem.shape, dtype = bool, order = 'F'))
    l_c.z[50:100,50:100] = True
    l_f.z[50:100,50:100] = True

    cfd = topo.FlowObject(cdem, method=method, sink_resolution=sink_resolution)
    ffd = topo.FlowObject(fdem, method=method, sink_resolution=sink_resolution)

    cd = cfd.dependencemap(l_c)
    fd = ffd.dependencemap(l_f)

    assert np.array_equal(cd, fd)

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_influence_map_order(order_dems, method, sink_resolution):
    cdem, fdem = order_dems
    l_c = cdem.duplicate_with_new_data(np.zeros(cdem.shape, dtype = bool, order = 'C'))
    l_f = fdem.duplicate_with_new_data(np.zeros(fdem.shape, dtype = bool, order = 'F'))
    l_c.z[50:100,50:100] = True
    l_f.z[50:100,50:100] = True

    cfd = topo.FlowObject(cdem, method=method, sink_resolution=sink_resolution)
    ffd = topo.FlowObject(fdem, method=method, sink_resolution=sink_resolution)

    cd = cfd.influencemap(l_c)
    fd = ffd.influencemap(l_f)

    assert np.array_equal(cd, fd)

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_getoutlets(wide_dem, method, sink_resolution):
    # The outlets determined by FlowObject.getoutlets should be a
    # superset of those determined by s.streampoi('outlets')

    fd = topo.FlowObject(wide_dem, method=method, sink_resolution=sink_resolution)
    s = topo.StreamObject(fd, threshold=1)

    soutlets = s.streampoi('outlets')
    sog = np.zeros(fd.shape, dtype=bool)
    sog[s.node_indices_where(soutlets)] = True

    foutlets = fd.getoutlets()
    fog = np.zeros(fd.shape, dtype=bool)
    fog[fd.unravel_index(foutlets)] = True

    assert np.all(fog[sog])

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_getoutlets_order(order_dems, method, sink_resolution):
    # Identified outlets should be invariant of the memory ordering.
    cdem, fdem = order_dems

    cfd = topo.FlowObject(cdem, method=method, sink_resolution=sink_resolution)
    ffd = topo.FlowObject(fdem, method=method, sink_resolution=sink_resolution)

    coutlets = cfd.getoutlets()
    cog = np.zeros(cfd.shape, dtype=bool)
    cog[cfd.unravel_index(coutlets)] = True

    foutlets = ffd.getoutlets()
    fog = np.zeros(ffd.shape, dtype=bool)
    fog[ffd.unravel_index(foutlets)] = True

    assert np.count_nonzero(cog) > 0
    assert np.array_equal(cog, fog)

@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_vertdistance2stream_order(order_dems, method, sink_resolution):
    cdem, fdem = order_dems

    cfd = topo.FlowObject(cdem, method=method, sink_resolution=sink_resolution)
    ffd = topo.FlowObject(fdem, method=method, sink_resolution=sink_resolution)

    cs = topo.StreamObject(cfd)
    fs = topo.StreamObject(ffd)

    cv = cfd.vertdistance2stream(cs, cdem)
    fv = ffd.vertdistance2stream(fs, fdem)

    assert np.array_equal(cv, fv)

    cv2 = cfd.vertdistance2stream(cs, fdem)
    fv2 = ffd.vertdistance2stream(fs, cdem)

    assert np.array_equal(cv2, fv2)


@pytest.mark.parametrize("method", ["d8"])
@pytest.mark.parametrize("sink_resolution", ["carve", "lcat"])
def test_flow_accumulation_leaves_the_weights_untouched(order_dems, method, sink_resolution):
    # Weights of either memory order and dtype, as an array or a
    # GridObject, give the expected accumulation in the FlowObject's
    # own order, and are never modified.
    for dem in order_dems:
        fd = topo.FlowObject(dem, method=method, sink_resolution=sink_resolution)
        unweighted = fd.flow_accumulation()
        assert unweighted.z.dtype == np.float32
        assert unweighted.z.flags[f"{fd.order}_CONTIGUOUS"]
        for order in ("C", "F"):
            for dtype in (np.float32, np.float64):
                w = np.full(dem.shape, 2.0, dtype=dtype, order=order)
                before = w.copy()
                acc = fd.flow_accumulation(w)
                assert np.array_equal(w, before)
                assert np.allclose(acc.z, 2.0 * unweighted.z)
                assert acc.z.dtype == np.float32
                assert acc.z.flags[f"{fd.order}_CONTIGUOUS"]
        g = fd.ezgetnal(dem, dtype=np.float32)
        before = g.z.copy()
        acc = fd.flow_accumulation(g)
        assert np.array_equal(g.z, before)
        assert np.allclose(acc.z, fd.flow_accumulation(dem.z.astype(np.float32)).z)
        assert np.allclose(fd.flow_accumulation(3.0).z, 3.0 * unweighted.z)
        ones = np.ones(dem.shape, dtype=np.float32, order=fd.order)
        assert np.array_equal(fd.flow_accumulation(ones).z, unweighted.z)
