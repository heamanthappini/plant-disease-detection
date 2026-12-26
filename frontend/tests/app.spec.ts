import { test, expect } from '@playwright/test';

test.describe('FloraGuard AI End-to-End Smoke Suite', () => {
  test('landing page renders hero and navigation', async ({ page }) => {
    await page.goto('/');
    await expect(page.getByText('Intelligent Crop Protection, Powered by AI.')).toBeVisible();
    await expect(page.getByRole('link', { name: /Detect Disease/i }).first()).toBeVisible();
  });

  test('scanner page displays honest status and upload controls', async ({ page }) => {
    await page.goto('/scanner');
    await expect(page.getByRole('heading', { name: /Leaf Disease Scanner/i })).toBeVisible();
    await expect(page.getByRole('button', { name: /Open Camera/i })).toBeVisible();
  });

  test('encyclopedia loads curated diseases and supports search', async ({ page }) => {
    await page.goto('/encyclopedia');
    await expect(page.getByRole('heading', { name: /Disease Encyclopedia/i })).toBeVisible();
    const search = page.getByPlaceholder(/Search crop, disease/i);
    await search.fill('early blight');
    await expect(page.getByText(/Early Blight/i).first()).toBeVisible();
  });

  test('federated lab shows honest idle state and privacy disclosure', async ({ page }) => {
    await page.goto('/federated');
    await expect(page.getByText(/Federated Learning Laboratory/i)).toBeVisible();
    await expect(page.getByText(/Local Simulation Disclosure/i)).toBeVisible();
  });
});
