import {
  Global,
  INestApplication,
  Module,
  UnauthorizedException,
} from '@nestjs/common';
import { getModelToken } from '@nestjs/mongoose';
import { AuthGuard } from '@nestjs/passport';
import { Test } from '@nestjs/testing';
import { createHash } from 'crypto';
import * as fs from 'fs/promises';
import { ObjectId } from 'mongodb';
import { Readable } from 'stream';
import * as request from 'supertest';
import { App } from 'supertest/types';
import {
  UltralyticsModel,
  UltralyticsModelSchema,
} from '../../../schemas/ultralytics-model.schema';
import { model as mongooseModel } from 'mongoose';
import { GRIDFS_BUCKETS, GridFSService } from '../../gridfs/gridfs.service';
import { AIModel } from '../../../schemas/ai-model.schema';
import { ChunkClientService } from '../../../shared/chunk-service/chunk.service';
import { AiModelModule } from '../ai-model.module';
import { AiModelService } from '../ai-model.service';

@Global()
@Module({
  providers: [{ provide: ChunkClientService, useValue: {} }],
  exports: [ChunkClientService],
})
class TestChunkModule {}

describe('Ultralytics model API (backend only)', () => {
  let app: INestApplication<App>;
  const id = new ObjectId().toHexString();
  const fileId = new ObjectId();
  const weights = Buffer.from([0x50, 0x4b, 0x00, 0xff, 0x80, 0x01]);
  const metadata = {
    name: 'track-segments',
    task: 'segment',
    classNames: ['straight', 'corner'],
    metadata: { epochs: 50, metrics: { map50: 0.92 } },
  };
  let storedBytes: Buffer;
  let savedModel: UltralyticsModel & { _id: string };
  const model = {
    create: jest.fn(),
    find: jest.fn(),
    findOne: jest.fn(),
    findById: jest.fn(),
  };
  const legacyModelService = {
    findOne: jest.fn(),
  };
  const gridfs = {
    uploadStream: jest.fn(),
    deleteFile: jest.fn(),
    getFileInfo: jest.fn(),
    downloadStream: jest.fn(),
  };
  let unlink: jest.SpyInstance<
    ReturnType<typeof fs.unlink>,
    Parameters<typeof fs.unlink>
  >;

  beforeAll(async () => {
    const module = await Test.createTestingModule({
      imports: [TestChunkModule, AiModelModule],
    })
      .overrideProvider(getModelToken(AIModel.name))
      .useValue({})
      .overrideProvider(AiModelService)
      .useValue(legacyModelService)
      .overrideProvider(getModelToken(UltralyticsModel.name))
      .useValue(model)
      .overrideProvider(GridFSService)
      .useValue(gridfs)
      .overrideGuard(AuthGuard('jwt'))
      .useValue({
        canActivate: (context: {
          switchToHttp: () => {
            getRequest: () => { headers: Record<string, string> };
          };
        }) => {
          if (
            context.switchToHttp().getRequest().headers.authorization !==
            'Bearer backend-test'
          ) {
            throw new UnauthorizedException();
          }
          return true;
        },
      })
      .compile();
    app = module.createNestApplication();
    app.useLogger(false);
    await app.init();
  });

  beforeEach(() => {
    jest.clearAllMocks();
    unlink = jest.spyOn(fs, 'unlink');
    model.create.mockImplementation((data: UltralyticsModel) => {
      savedModel = { ...data, _id: id };
      return Promise.resolve(savedModel);
    });
    gridfs.uploadStream.mockImplementation(async (stream: Readable) => {
      const chunks: Buffer[] = [];
      for await (const chunk of stream) {
        chunks.push(chunk as Buffer);
      }
      storedBytes = Buffer.concat(chunks);
      return fileId;
    });
    gridfs.deleteFile.mockResolvedValue(undefined);
    model.findById.mockImplementation(() => ({
      exec: () => Promise.resolve(savedModel),
    }));
    gridfs.getFileInfo.mockResolvedValue({ length: weights.length });
    gridfs.downloadStream.mockImplementation(() =>
      Promise.resolve(Readable.from([storedBytes])),
    );
  });

  afterEach(() => jest.restoreAllMocks());
  afterAll(async () => {
    await app?.close();
  });

  const upload = (
    raw = JSON.stringify(metadata),
    bytes = weights,
    filename = 'best.pt',
  ) =>
    request(app.getHttpServer())
      .post('/ai-model/ultralytics')
      .set('Authorization', 'Bearer backend-test')
      .field('metadata', raw)
      .attach('file', bytes, filename);

  const expectTemporaryFileRemoved = async () => {
    expect(unlink).toHaveBeenCalledTimes(1);
    const temporaryPath = unlink.mock.calls[0][0] as string;
    await expect(fs.stat(temporaryPath)).rejects.toMatchObject({
      code: 'ENOENT',
    });
  };

  it('stores exact binary weights and ordered labels, then streams the original file', async () => {
    const response = await upload().expect(201);
    expect(response.body).toMatchObject({
      ...metadata,
      _id: id,
      framework: 'ultralytics',
      annotationFormat: 'labelme',
      filename: 'best.pt',
      sizeBytes: weights.length,
      modelFileId: fileId.toHexString(),
      sha256: createHash('sha256').update(weights).digest('hex'),
    });
    expect(storedBytes).toEqual(weights);
    expect(gridfs.uploadStream).toHaveBeenCalledWith(
      expect.any(Readable),
      'best.pt',
      expect.objectContaining({ name: metadata.name }),
      GRIDFS_BUCKETS.ULTRALYTICS_MODELS,
    );
    await expectTemporaryFileRemoved();

    const download = await request(app.getHttpServer())
      .get(`/ai-model/ultralytics/${id}/file`)
      .set('Authorization', 'Bearer backend-test')
      .expect(200)
      .expect('Content-Type', 'application/octet-stream')
      .expect('Content-Length', String(weights.length));
    expect(download.body).toEqual(weights);
    expect(download.headers['content-disposition']).toBe(
      "attachment; filename=\"model.pt\"; filename*=UTF-8''best.pt",
    );
    expect(gridfs.downloadStream).toHaveBeenCalledWith(
      fileId,
      GRIDFS_BUCKETS.ULTRALYTICS_MODELS,
    );
  });

  it('requires authentication before accepting files', async () => {
    await request(app.getHttpServer())
      .post('/ai-model/ultralytics')
      .field('metadata', JSON.stringify(metadata))
      .attach('file', weights, 'best.pt')
      .expect(401);
    expect(gridfs.uploadStream).not.toHaveBeenCalled();
    expect(unlink).not.toHaveBeenCalled();
  });

  it('stores position checkpoints with a distinct task and annotation format', async () => {
    const positionMetadata = {
      ...metadata,
      name: 'track-position',
      task: 'position',
      metadata: { format: 'acla-yolo-position-v1', metrics: { val_mae: 0.25 } },
    };
    const response = await upload(JSON.stringify(positionMetadata)).expect(201);
    expect(response.body).toMatchObject({
      ...positionMetadata,
      annotationFormat: 'position',
      sha256: createHash('sha256').update(weights).digest('hex'),
    });
    expect(storedBytes).toEqual(weights);
    expect(gridfs.uploadStream).toHaveBeenCalledWith(
      expect.any(Readable),
      'best.pt',
      expect.objectContaining({ annotationFormat: 'position' }),
      GRIDFS_BUCKETS.ULTRALYTICS_MODELS,
    );
    const StoredModel = mongooseModel('PositionUploadTest', UltralyticsModelSchema);
    await expect(new StoredModel(savedModel).validate()).resolves.toBeUndefined();
    await expectTemporaryFileRemoved();
  });

  it.each(['best.onnx', 'best.ONNX'])(
    'preserves the published position ONNX contract and binary download: %s',
    async (filename) => {
      const positionMetadata = {
        name: 'track-position',
        task: 'position',
        classNames: ['straight', 'corner'],
        metadata: {
          format: 'acla-yolo-position-v3',
          artifactFormat: 'onnx',
          trainingRunId: 'run-001',
          imgsz: 640,
          categories: { game: ['AC', 'ACC'], map_name: ['Monza'] },
          outputNames: [
            'reference_delta_x',
            'reference_delta_y',
            'reference_delta_z',
            'centerline_delta_x',
            'centerline_delta_y',
            'centerline_delta_z',
          ],
          targetDefinition: 'reference_position - current_position',
          coordinateUnits: 'source_coordinates',
          metrics: { val_mae: 0.25 },
          inference: {
            schemaVersion: 1,
            opset: 17,
            inputs: {
              images: { dtype: 'float32', shape: [1, 3, 640, 640] },
              references: { dtype: 'float32', shape: [1, 2, 3] },
              context: { dtype: 'float32', shape: [1, 4] },
            },
            outputs: {
              deltas: { dtype: 'float32', shape: [1, 2, 3] },
              predictions: { dtype: 'float32', shape: [1, 38, 8400] },
              prototypes: { dtype: 'float32', shape: [1, 32, 160, 160] },
            },
            image: {
              colorSpace: 'RGB',
              layout: 'NCHW',
              scale: 1 / 255,
              resize: 'letterbox',
              paddingValue: 114,
              sizeRounding: 'ties-to-even',
              paddingPlacement: 'center-floor',
            },
            referenceOrder: ['reference', 'centerline'],
            coordinateOrder: ['x', 'y', 'z'],
            contextOrder: ['normalized_position', 'game', 'map_name'],
            categoryEncoding: 'one-hot',
          },
        },
      };
      const response = await upload(
        JSON.stringify(positionMetadata),
        weights,
        filename,
      ).expect(201);
      expect(response.body).toMatchObject({
        ...positionMetadata,
        annotationFormat: 'position',
        filename,
        sizeBytes: weights.length,
        sha256: createHash('sha256').update(weights).digest('hex'),
      });
      expect(response.body.metadata).toEqual(positionMetadata.metadata);
      expect(gridfs.uploadStream).toHaveBeenCalledWith(
        expect.any(Readable),
        filename,
        expect.objectContaining({ annotationFormat: 'position' }),
        GRIDFS_BUCKETS.ULTRALYTICS_MODELS,
      );
      const StoredModel = mongooseModel(
        'PositionOnnxUploadTest',
        UltralyticsModelSchema,
      );
      const document = new StoredModel(savedModel);
      await expect(document.validate()).resolves.toBeUndefined();
      expect(document.toObject().metadata).toEqual(positionMetadata.metadata);
      await expectTemporaryFileRemoved();

      const sort = jest.fn().mockReturnValue({
        exec: () => Promise.resolve([savedModel]),
      });
      model.find.mockReturnValue({ sort });
      await request(app.getHttpServer())
        .get('/ai-model/ultralytics?name=track-position')
        .set('Authorization', 'Bearer backend-test')
        .expect(200, [response.body]);
      await request(app.getHttpServer())
        .get(`/ai-model/ultralytics/${id}`)
        .set('Authorization', 'Bearer backend-test')
        .expect(200, response.body);
      const download = await request(app.getHttpServer())
        .get(`/ai-model/ultralytics/${id}/file`)
        .set('Authorization', 'Bearer backend-test')
        .expect(200)
        .expect('Content-Type', 'application/octet-stream')
        .expect('Content-Length', String(weights.length));
      expect(download.body).toEqual(weights);
      expect(download.headers['content-disposition']).toBe(
        `attachment; filename="model.onnx"; filename*=UTF-8''${encodeURIComponent(filename)}`,
      );
    },
  );

  it('requires authentication for the Ultralytics list instead of treating the family as a generic ID', async () => {
    await request(app.getHttpServer()).get('/ai-model/ultralytics').expect(401);
    expect(legacyModelService.findOne).not.toHaveBeenCalled();
    expect(model.find).not.toHaveBeenCalled();
  });

  it('keeps the existing generic model lookup available', async () => {
    const existingModel = { _id: id, modelType: 'imitation_learning' };
    legacyModelService.findOne.mockResolvedValueOnce(existingModel);
    await request(app.getHttpServer())
      .get(`/ai-model/${id}`)
      .expect(200, existingModel);
    expect(legacyModelService.findOne).toHaveBeenCalledWith(id);
    expect(model.findById).not.toHaveBeenCalled();
  });

  it('accepts task names outside the standard Ultralytics tasks', async () => {
    const response = await upload(
      JSON.stringify({ ...metadata, task: 'custom-task' }),
    ).expect(201);
    expect(response.body.task).toBe('custom-task');
    expect(model.create).toHaveBeenCalledWith(
      expect.objectContaining({ task: 'custom-task' }),
    );
    await expectTemporaryFileRemoved();
  });

  it.each([
    'invalid JSON',
    'null',
    '[]',
    JSON.stringify({ ...metadata, name: '' }),
    JSON.stringify({ ...metadata, classNames: [] }),
    JSON.stringify({ ...metadata, classNames: ['corner', 'corner'] }),
    JSON.stringify({ ...metadata, classNames: [1] }),
    JSON.stringify({ ...metadata, metadata: [] }),
  ])(
    'rejects invalid metadata and removes the temporary file: %s',
    async (raw) => {
      await upload(raw).expect(400);
      expect(gridfs.uploadStream).not.toHaveBeenCalled();
      expect(model.create).not.toHaveBeenCalled();
      await expectTemporaryFileRemoved();
    },
  );

  it('rejects a missing file', async () => {
    await request(app.getHttpServer())
      .post('/ai-model/ultralytics')
      .set('Authorization', 'Bearer backend-test')
      .field('metadata', JSON.stringify(metadata))
      .expect(400);
    expect(model.create).not.toHaveBeenCalled();
  });

  it('rejects missing metadata and cleans up the uploaded file', async () => {
    await request(app.getHttpServer())
      .post('/ai-model/ultralytics')
      .set('Authorization', 'Bearer backend-test')
      .attach('file', weights, 'best.pt')
      .expect(400);
    expect(gridfs.uploadStream).not.toHaveBeenCalled();
    await expectTemporaryFileRemoved();
  });

  it.each(['best.pt', 'best.onnx'])(
    'rejects empty files before writing to GridFS: %s',
    async (filename) => {
      await upload(JSON.stringify(metadata), Buffer.alloc(0), filename).expect(400);
      expect(gridfs.uploadStream).not.toHaveBeenCalled();
      await expectTemporaryFileRemoved();
    },
  );

  it.each(['labels.json', 'best.onnx.json', 'best.onnx.exe'])(
    'rejects unsupported file extensions: %s',
    async (filename) => {
      await upload(JSON.stringify(metadata), weights, filename).expect(400);
      expect(gridfs.uploadStream).not.toHaveBeenCalled();
    },
  );

  it('deletes GridFS weights when saving the metadata fails', async () => {
    model.create.mockRejectedValueOnce(new Error('Database write failed'));
    await upload().expect(500);
    expect(gridfs.deleteFile).toHaveBeenCalledWith(
      fileId,
      GRIDFS_BUCKETS.ULTRALYTICS_MODELS,
    );
    await expectTemporaryFileRemoved();
  });

  it('does not create metadata when GridFS fails and still removes the temporary file', async () => {
    gridfs.uploadStream.mockRejectedValueOnce(new Error('GridFS unavailable'));
    await upload().expect(500);
    expect(model.create).not.toHaveBeenCalled();
    await expectTemporaryFileRemoved();
  });

  it('lists stored metadata with an exact name filter, newest first', async () => {
    const sort = jest.fn().mockReturnValue({ exec: () => Promise.resolve([]) });
    model.find.mockReturnValue({ sort });
    await request(app.getHttpServer())
      .get('/ai-model/ultralytics?name=track-segments')
      .set('Authorization', 'Bearer backend-test')
      .expect(200, []);
    expect(model.find).toHaveBeenCalledWith({ name: 'track-segments' });
    expect(sort).toHaveBeenCalledWith({ createdAt: -1, _id: -1 });
  });

  it('returns the newest segmentation model and its ordered labels for Track Vision', async () => {
    await upload().expect(201);
    const sort = jest.fn().mockReturnValue({ exec: () => Promise.resolve(savedModel) });
    model.findOne.mockReturnValue({ sort });
    const response = await request(app.getHttpServer())
      .get('/ai-model/ultralytics/track-vision')
      .set('Authorization', 'Bearer backend-test')
      .expect(200)
      .expect('Cache-Control', 'no-store');
    expect(response.body).toEqual({
      id, name: metadata.name, task: 'segment', classNames: metadata.classNames,
      sizeBytes: weights.length, sha256: savedModel.sha256,
      downloadPath: `/ai-model/ultralytics/${id}/file`,
    });
    expect(model.findOne).toHaveBeenCalledWith({
      task: 'segment',
      $or: [
        { 'metadata.segmentationPrimary': true },
        {
          'metadata.segmentationPrimary': { $exists: false },
          'metadata.segmentationLayer': { $ne: 'driving-use' },
        },
      ],
    });
    expect(sort).toHaveBeenCalledWith({ createdAt: -1, _id: -1 });
    expect(model.findById).not.toHaveBeenCalled();
    expect(gridfs.downloadStream).not.toHaveBeenCalled();
  });

  it.each([new ObjectId().toHexString(), 'invalid'])(
    'returns a driving-use link only for a valid model ID (%s)',
    async (drivingUseModelId) => {
      await upload().expect(201);
      savedModel.metadata = { ...savedModel.metadata, drivingUseModelId };
      model.findOne.mockReturnValue({
        sort: () => ({ exec: () => Promise.resolve(savedModel) }),
      });

      const response = await request(app.getHttpServer())
        .get('/ai-model/ultralytics/track-vision')
        .set('Authorization', 'Bearer backend-test')
        .expect(200);

      if (drivingUseModelId === 'invalid') {
        expect(response.body).not.toHaveProperty('drivingUseModelId');
      } else {
        expect(response.body.drivingUseModelId).toBe(drivingUseModelId);
      }
    },
  );

  it('exposes configured segmentation layer names and linked models', async () => {
    await upload().expect(201);
    const companionId = new ObjectId().toHexString();
    savedModel.metadata = {
      ...savedModel.metadata,
      segmentationPrimary: true,
      segmentationLayer: 'surface',
      segmentationLayers: ['surface', 'routes'],
      segmentationLayerModelIds: { routes: companionId },
    };
    model.findOne.mockReturnValue({
      sort: () => ({ exec: () => Promise.resolve(savedModel) }),
    });

    const response = await request(app.getHttpServer())
      .get('/ai-model/ultralytics/track-vision')
      .set('Authorization', 'Bearer backend-test')
      .expect(200);

    expect(response.body).toMatchObject({
      segmentationLayer: 'surface',
      segmentationLayers: ['surface', 'routes'],
      segmentationLayerModelIds: { routes: companionId },
    });
  });

  it('requires authentication for Track Vision metadata', async () => {
    await request(app.getHttpServer()).get('/ai-model/ultralytics/track-vision').expect(401);
    expect(model.findOne).not.toHaveBeenCalled();
  });

  it('returns 404 when no segmentation model is available', async () => {
    model.findOne.mockReturnValue({
      sort: () => ({ exec: () => Promise.resolve(null) }),
    });
    await request(app.getHttpServer())
      .get('/ai-model/ultralytics/track-vision')
      .set('Authorization', 'Bearer backend-test')
      .expect(404);
    expect(model.findById).not.toHaveBeenCalled();
  });

  it('rejects malformed IDs without querying MongoDB', async () => {
    await request(app.getHttpServer())
      .get('/ai-model/ultralytics/invalid')
      .set('Authorization', 'Bearer backend-test')
      .expect(400);
    expect(model.findById).not.toHaveBeenCalled();
  });

  it('returns 404 for a missing model', async () => {
    model.findById.mockReturnValueOnce({ exec: () => Promise.resolve(null) });
    await request(app.getHttpServer())
      .get(`/ai-model/ultralytics/${id}`)
      .set('Authorization', 'Bearer backend-test')
      .expect(404);
  });

  it('returns 404 when the stored file is missing', async () => {
    await upload().expect(201);
    gridfs.getFileInfo.mockResolvedValueOnce(null);
    await request(app.getHttpServer())
      .get(`/ai-model/ultralytics/${id}/file`)
      .set('Authorization', 'Bearer backend-test')
      .expect(404);
    expect(gridfs.downloadStream).not.toHaveBeenCalled();
  });
});
