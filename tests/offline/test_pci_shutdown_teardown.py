import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


def extract_function(source: str, name: str) -> str:
    m = re.search(rf"(?m)^static void {name}\([^;\n]*\)\n\{{[\s\S]*?\n\}}", source)
    if not m:
        raise AssertionError(f"could not extract {name} from pci_driver.c")
    return m.group(0)


FIXTURE = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint32_t u32;
typedef uint8_t u8;

struct device { int unused; };
struct pci_bus { u8 number; };
struct pci_dev {
    struct device dev;
    struct pci_bus *bus;
    unsigned int devfn;
    void *drvdata;
    bool is_physfn;
};
struct nv_rs_gpu_owner { int id; };
struct nv_rs_pci { int refs; };

#define PCI_SLOT(devfn) ((devfn) >> 3)
#define CONFIG_PM 1
#define dev_warn(dev, fmt, ...) ((void)(dev))
#define msecs_to_jiffies(ms) ((unsigned long)(ms))
static unsigned long jiffies = 1000;

enum {
    EV_PM_GET_NORESUME = 1,
    EV_PM_BARRIER,
    EV_PM_ERR_STOP,
    EV_ACPI_UNREG,
    EV_ACPI_SHUTDOWN,
    EV_HWMON_UNREG,
    EV_HWMON_SHUTDOWN,
    EV_BEGIN_REMOVE_OPEN,
    EV_WAIT_DIAG_OPEN,
    EV_UNREG_OPEN,
    EV_RMAPI_REMOVE,
    EV_RMAPI_SHUTDOWN,
    EV_SET_DRVDATA_NULL,
    EV_RT_STOP,
    EV_RT_STOP_BOUNDED,
    EV_PM_SUSPEND_CLEANUP,
    EV_QUIESCE_DMA,
    EV_UNMAP_DMA,
    EV_OWNER_REMOVE,
    EV_OWNER_SHUTDOWN,
    EV_REVOKE_BM,
    EV_CLEAR_MASTER,
    EV_UDELAY_1,
};

static int events[64];
static int event_count;
static bool stub_suspended;
static bool stub_acpi_idle;
static bool stub_hwmon_idle;
static bool stub_diag_idle;
static bool stub_rmapi_retired;
static bool stub_worker_stopped;
static bool stub_defer_dma;
static int stub_quiesce_rc;
static bool stub_owner_retired;
static unsigned long expected_deadline;
static struct nv_rs_pci mock_lease;
static struct nv_rs_gpu_owner mock_owner;

static void record(int ev)
{
    assert(event_count < (int)(sizeof(events) / sizeof(events[0])));
    events[event_count++] = ev;
}

static void reset_state(struct pci_dev *pdev, struct pci_bus *bus, bool with_owner)
{
    memset(events, 0, sizeof(events));
    event_count = 0;
    jiffies = 1000;
    expected_deadline = jiffies + 10000;
    stub_suspended = false;
    stub_acpi_idle = true;
    stub_hwmon_idle = true;
    stub_diag_idle = true;
    stub_rmapi_retired = true;
    stub_worker_stopped = true;
    stub_defer_dma = false;
    stub_quiesce_rc = 0;
    stub_owner_retired = true;
    mock_lease.refs = 1;
    bus->number = 0x03;
    memset(pdev, 0, sizeof(*pdev));
    pdev->bus = bus;
    pdev->devfn = 0;
    pdev->drvdata = with_owner ? &mock_owner : NULL;
}

static int find_event(int ev)
{
    int i;
    for (i = 0; i < event_count; i++)
        if (events[i] == ev)
            return i;
    return -1;
}

static int count_event(int ev)
{
    int i, n = 0;
    for (i = 0; i < event_count; i++)
        if (events[i] == ev)
            n++;
    return n;
}

static unsigned int nv_rs_deadline_remaining_ms(unsigned long deadline)
{
    assert(deadline == expected_deadline);
    return (jiffies < deadline) ? (unsigned int)(deadline - jiffies) : 0;
}
static int pci_domain_nr(struct pci_bus *bus) { (void)bus; return 0; }
static void *pci_get_drvdata(struct pci_dev *pdev) { return pdev->drvdata; }
static void pci_set_drvdata(struct pci_dev *pdev, void *data)
{
    pdev->drvdata = data;
    if (!data)
        record(EV_SET_DRVDATA_NULL);
}
static void pci_clear_master(struct pci_dev *pdev) { (void)pdev; record(EV_CLEAR_MASTER); }
static void udelay(unsigned int us) { assert(us == 1); record(EV_UDELAY_1); }
static void pm_runtime_get_noresume(struct device *dev) { (void)dev; record(EV_PM_GET_NORESUME); }
static void pm_runtime_barrier(struct device *dev) { (void)dev; record(EV_PM_BARRIER); }
static void nv_rs_open_trace(const char *tag) { (void)tag; }
static void nv_rs_acpi_power_unregister(struct pci_dev *pdev) { (void)pdev; record(EV_ACPI_UNREG); }
static bool nv_rs_acpi_power_shutdown(struct pci_dev *pdev, unsigned long deadline)
{
    (void)pdev;
    assert(deadline == expected_deadline);
    record(EV_ACPI_SHUTDOWN);
    return stub_acpi_idle;
}
static void nv_rs_hwmon_unregister(struct pci_dev *pdev) { (void)pdev; record(EV_HWMON_UNREG); }
static bool nv_rs_hwmon_shutdown(struct pci_dev *pdev, unsigned long deadline)
{
    (void)pdev;
    assert(deadline == expected_deadline);
    record(EV_HWMON_SHUTDOWN);
    return stub_hwmon_idle;
}
static void nv_rs_gpu_owner_begin_remove_open(struct nv_rs_gpu_owner *o)
{
    assert(o == &mock_owner);
    record(EV_BEGIN_REMOVE_OPEN);
}
static bool nv_rs_gpu_owner_wait_diagnostic_open(struct nv_rs_gpu_owner *o, unsigned int ms)
{
    assert(o == &mock_owner && ms <= 10000);
    record(EV_WAIT_DIAG_OPEN);
    return stub_diag_idle;
}
static void nv_rs_gpu_owner_unregister_open(struct nv_rs_gpu_owner *o)
{
    assert(o == &mock_owner);
    record(EV_UNREG_OPEN);
}
static void nv_rs_rmapi_node_gpu_remove(struct pci_dev *pdev)
{
    (void)pdev;
    record(EV_RMAPI_REMOVE);
}
static bool nv_rs_rmapi_node_gpu_shutdown(struct pci_dev *pdev, unsigned long deadline)
{
    (void)pdev;
    assert(deadline == expected_deadline);
    record(EV_RMAPI_SHUTDOWN);
    return stub_rmapi_retired;
}
static struct nv_rs_pci *nv_rs_gpu_owner_pci_get(struct nv_rs_gpu_owner *o)
{
    assert(o == &mock_owner);
    mock_lease.refs++;
    return &mock_lease;
}
static void nv_rs_pci_put(struct nv_rs_pci *p)
{
    assert(p == &mock_lease && p->refs > 1);
    p->refs--;
}
static bool nv_rs_pci_is_suspended(struct nv_rs_pci *p)
{
    assert(p == &mock_lease);
    return stub_suspended;
}
static void nv_rs_pci_pm_runtime_err_stop(struct nv_rs_pci *p)
{
    assert(p == &mock_lease);
    record(EV_PM_ERR_STOP);
}
static int nv_rs_gpu_owner_runtime_stop(struct nv_rs_gpu_owner *o)
{
    assert(o == &mock_owner);
    record(EV_RT_STOP);
    return 0;
}
static bool nv_rs_gpu_owner_runtime_stop_bounded(struct nv_rs_gpu_owner *o, unsigned int ms)
{
    assert(o == &mock_owner && ms <= 10000);
    record(EV_RT_STOP_BOUNDED);
    return stub_worker_stopped;
}
static int nv_rs_gpu_pm_suspend_cleanup(u32 gpu_id, bool removing)
{
    assert(gpu_id == 0x00000300U && removing);
    record(EV_PM_SUSPEND_CLEANUP);
    return 0;
}
static void nv_rs_modeset_dma_note_gpu_quiescence(u32 gpu_id, bool quiesced)
{
    assert(gpu_id == 0x00000300U && quiesced);
}
static void nv_rs_pci_revoke_bus_master_for_suspend(struct nv_rs_pci *p)
{
    assert(p == &mock_lease);
    record(EV_REVOKE_BM);
}
static int nv_rs_pci_quiesce_dma(struct nv_rs_pci *p)
{
    assert(p == &mock_lease);
    record(EV_QUIESCE_DMA);
    return stub_quiesce_rc;
}
static bool nv_rs_rmapi_defer_pci_dma_unmap(struct nv_rs_pci *p)
{
    assert(p == &mock_lease);
    return stub_defer_dma;
}
static void nv_rs_rmapi_unmap_pci_dma(struct nv_rs_pci *p)
{
    assert(p == &mock_lease);
    record(EV_UNMAP_DMA);
}
static void nv_rs_gpu_owner_remove(struct nv_rs_gpu_owner *o)
{
    assert(o == &mock_owner);
    record(EV_OWNER_REMOVE);
}
static bool nv_rs_gpu_owner_shutdown(struct nv_rs_gpu_owner *o, unsigned long deadline)
{
    assert(o == &mock_owner && deadline == expected_deadline);
    record(EV_OWNER_SHUTDOWN);
    return stub_owner_retired;
}
static u32 nv_rs_pdev_gpu_id(struct pci_dev *pdev)
{
    return (((u32)pci_domain_nr(pdev->bus) & 0xffffu) << 16) |
           ((u32)pdev->bus->number << 8) | (u32)PCI_SLOT(pdev->devfn);
}
"""

MAIN = r"""
int main(void)
{
    struct pci_bus bus;
    struct pci_dev pdev;

    /* 1. Normal shutdown pins runtime PM first, never touches misc_deregister, and runs full
     * bounded teardown in exact order before clearing Bus Master. */
    reset_state(&pdev, &bus, true);
    nv_rs_shutdown(&pdev);
    assert(pdev.drvdata == NULL && mock_lease.refs == 1);
    assert(count_event(EV_UNREG_OPEN) == 0 && count_event(EV_ACPI_UNREG) == 0 &&
           count_event(EV_HWMON_UNREG) == 0 && count_event(EV_RMAPI_REMOVE) == 0 &&
           count_event(EV_RT_STOP) == 0 && count_event(EV_OWNER_REMOVE) == 0 &&
           count_event(EV_REVOKE_BM) == 0);
    assert(find_event(EV_PM_GET_NORESUME) < find_event(EV_PM_BARRIER));
    assert(find_event(EV_PM_BARRIER) < find_event(EV_PM_ERR_STOP));
    assert(find_event(EV_PM_ERR_STOP) < find_event(EV_ACPI_SHUTDOWN));
    assert(find_event(EV_ACPI_SHUTDOWN) < find_event(EV_HWMON_SHUTDOWN));
    assert(find_event(EV_HWMON_SHUTDOWN) < find_event(EV_BEGIN_REMOVE_OPEN));
    assert(find_event(EV_BEGIN_REMOVE_OPEN) < find_event(EV_WAIT_DIAG_OPEN));
    assert(find_event(EV_WAIT_DIAG_OPEN) < find_event(EV_RMAPI_SHUTDOWN));
    assert(find_event(EV_RMAPI_SHUTDOWN) < find_event(EV_SET_DRVDATA_NULL));
    assert(find_event(EV_SET_DRVDATA_NULL) < find_event(EV_RT_STOP_BOUNDED));
    assert(find_event(EV_RT_STOP_BOUNDED) < find_event(EV_PM_SUSPEND_CLEANUP));
    assert(find_event(EV_PM_SUSPEND_CLEANUP) < find_event(EV_QUIESCE_DMA));
    assert(find_event(EV_QUIESCE_DMA) < find_event(EV_UNMAP_DMA));
    assert(find_event(EV_UNMAP_DMA) < find_event(EV_OWNER_SHUTDOWN));
    assert(find_event(EV_OWNER_SHUTDOWN) < find_event(EV_CLEAR_MASTER));
    assert(find_event(EV_CLEAR_MASTER) < find_event(EV_UDELAY_1));

    /* 2. Already-removed device (drvdata == NULL) still clears Bus Master and delays 1us. */
    reset_state(&pdev, &bus, false);
    nv_rs_shutdown(&pdev);
    assert(event_count == 2 && events[0] == EV_CLEAR_MASTER && events[1] == EV_UDELAY_1);

    /* 3. Device already suspended (D3hot / failed pm_runtime_resume) skips all live MMIO/GSP. */
    reset_state(&pdev, &bus, true);
    stub_suspended = true;
    nv_rs_shutdown(&pdev);
    assert(pdev.drvdata == NULL && mock_lease.refs == 1);
    assert(count_event(EV_PM_GET_NORESUME) == 1 && count_event(EV_PM_BARRIER) == 1);
    assert(count_event(EV_RMAPI_SHUTDOWN) == 0 && count_event(EV_PM_SUSPEND_CLEANUP) == 0 &&
           count_event(EV_QUIESCE_DMA) == 0 && count_event(EV_UNMAP_DMA) == 0 &&
           count_event(EV_OWNER_SHUTDOWN) == 0);
    assert(count_event(EV_CLEAR_MASTER) == 1 && count_event(EV_UDELAY_1) == 1);

    /* 4. Diagnostic open / ACPI / hwmon / RMAPI / worker timeouts skip BAR0/DMA free and
     * revoke Bus Master cleanly without calling misc_deregister. */
    for (int mode = 0; mode < 5; mode++) {
        reset_state(&pdev, &bus, true);
        if (mode == 0) stub_diag_idle = false;
        if (mode == 1) stub_acpi_idle = false;
        if (mode == 2) stub_hwmon_idle = false;
        if (mode == 3) stub_rmapi_retired = false;
        if (mode == 4) stub_worker_stopped = false;
        nv_rs_shutdown(&pdev);
        assert(mock_lease.refs == 1 && pdev.drvdata == NULL);
        assert(count_event(EV_UNREG_OPEN) == 0);
        assert(count_event(EV_PM_SUSPEND_CLEANUP) == 0 && count_event(EV_QUIESCE_DMA) == 0);
        assert(count_event(EV_UNMAP_DMA) == 0 && count_event(EV_OWNER_SHUTDOWN) == 0);
        assert(count_event(EV_REVOKE_BM) == 1 && count_event(EV_CLEAR_MASTER) == 1 &&
               count_event(EV_UDELAY_1) == 1);
    }

    /* 5. Incomplete PCIe DMA quiesce (-ETIMEDOUT) keeps DMA/BAR0 pinned and revokes Bus Master. */
    reset_state(&pdev, &bus, true);
    stub_quiesce_rc = -ETIMEDOUT;
    nv_rs_shutdown(&pdev);
    assert(mock_lease.refs == 1);
    assert(count_event(EV_QUIESCE_DMA) == 1);
    assert(count_event(EV_UNMAP_DMA) == 0 && count_event(EV_OWNER_SHUTDOWN) == 0);
    assert(count_event(EV_REVOKE_BM) == 1 && count_event(EV_CLEAR_MASTER) == 1 &&
           count_event(EV_UDELAY_1) == 1);

    /* 6. Non-PCIe device (-ENODEV from quiesce) MUST clear Bus Master BEFORE unmapping DMA. */
    reset_state(&pdev, &bus, true);
    stub_quiesce_rc = -ENODEV;
    nv_rs_shutdown(&pdev);
    assert(mock_lease.refs == 1);
    assert(find_event(EV_QUIESCE_DMA) < find_event(EV_CLEAR_MASTER));
    assert(find_event(EV_CLEAR_MASTER) < find_event(EV_UNMAP_DMA));
    assert(find_event(EV_UNMAP_DMA) < find_event(EV_OWNER_SHUTDOWN));
    assert(count_event(EV_REVOKE_BM) == 0);

    /* 7. Owner shutdown timeout revokes Bus Master and clears master cleanly. */
    reset_state(&pdev, &bus, true);
    stub_owner_retired = false;
    nv_rs_shutdown(&pdev);
    assert(mock_lease.refs == 1);
    assert(count_event(EV_OWNER_SHUTDOWN) == 1 && count_event(EV_REVOKE_BM) == 1 &&
           count_event(EV_CLEAR_MASTER) == 1 && count_event(EV_UDELAY_1) == 1);

    /* 8. Normal .remove preserves existing unbounded remove path. */
    reset_state(&pdev, &bus, true);
    nv_rs_remove(&pdev);
    assert(pdev.drvdata == NULL && mock_lease.refs == 1);
    assert(count_event(EV_ACPI_UNREG) == 1 && count_event(EV_HWMON_UNREG) == 1 &&
           count_event(EV_UNREG_OPEN) == 1 && count_event(EV_RMAPI_REMOVE) == 1 &&
           count_event(EV_RT_STOP) == 1 && count_event(EV_PM_SUSPEND_CLEANUP) == 1 &&
           count_event(EV_UNMAP_DMA) == 1 && count_event(EV_OWNER_REMOVE) == 1);
    assert(count_event(EV_RMAPI_SHUTDOWN) == 0 && count_event(EV_QUIESCE_DMA) == 0 &&
           count_event(EV_OWNER_SHUTDOWN) == 0 && count_event(EV_UDELAY_1) == 0);

    return 0;
}
"""


class PciShutdownTeardownTest(unittest.TestCase):
    def test_pci_shutdown_and_remove_teardown_contracts(self):
        source = (ROOT / "kernel-open/nvidia/pci_driver.c").read_text(encoding="utf-8")
        extracted = "\n\n".join(
            extract_function(source, name)
            for name in ("nv_rs_teardown_device", "nv_rs_remove", "nv_rs_shutdown")
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "pci_shutdown_test.c"
            binary = Path(tmp) / "pci_shutdown_test"
            src.write_text(f"{FIXTURE}\n{extracted}\n{MAIN}\n", encoding="utf-8")
            subprocess.run(
                [os.environ.get("CC", "cc"), "-Wall", "-Wextra", "-Werror", str(src), "-o", str(binary)],
                check=True,
            )
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
